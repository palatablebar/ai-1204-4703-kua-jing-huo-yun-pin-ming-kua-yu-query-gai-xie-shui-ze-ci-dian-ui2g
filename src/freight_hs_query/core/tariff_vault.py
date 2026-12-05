"""SQLite WAL 税则词典、纪元版本、扩展缓存与追踪单持久化层。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator


DEFAULT_POLICY: dict[str, Any] = {
    "policy_version": "2026.1",
    "tokenizer": {
        "preserve_combining_marks": True,
        "normalize_fullwidth": True,
        "strip_zero_width": True,
        "max_token_length": 64,
    },
    "expansion": {
        "max_synonyms_per_term": 8,
        "cross_lingual_decay": 0.85,
        "abbrev_expansion_weight": 0.9,
        "exact_term_weight": 1.0,
        "cache_ttl_seconds": 3600,
    },
    "ranking": {
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "rrf_k": 60.0,
        "rrf_weight": 0.6,
        "quantile_weight": 0.4,
        "lexical_channel_weight": 0.52,
        "semantic_channel_weight": 0.48,
        "logit_scale": 6.0,
        "top_k": 5,
        "prefill_aligned_boost": 0.03,
        "prefill_severe_gap": 0.18,
        "physical_demotion_logit_penalty": 20.0,
    },
    "ambiguity_gate": {
        "default_temperature": 1.35,
        "min_temperature": 0.25,
        "max_temperature": 5.0,
        "min_confidence_auto_pass": 0.58,
        "min_top2_margin": 0.12,
        "max_normalized_entropy": 0.78,
        "ood_min_lexical_coverage": 0.15,
        "ood_min_semantic_cosine": 0.22,
    },
}


def utc_now_iso() -> str:
    """返回标准 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_digest(payload: Any) -> str:
    """对任意 JSON 可序列化对象计算稳定 SHA-256 摘要前 16 位。"""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _optional_float(value: Any) -> float | None:
    """将可缺省的物理上限数值转换为 float，空值或非数值返回 None。"""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_policy_config(policy_path: str | Path | None = None) -> dict[str, Any]:
    """加载策略配置 JSON 并与默认值深度合并。"""
    merged = json.loads(json.dumps(DEFAULT_POLICY))
    if policy_path is None:
        return merged
    path = Path(policy_path)
    if not path.is_file():
        return merged
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key, val in raw.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key].update(val)
        else:
            merged[key] = val
    return merged


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tariff_epochs (
    epoch_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_until TEXT,
    status TEXT NOT NULL,
    lock_version INTEGER NOT NULL DEFAULT 1,
    glossary_revision INTEGER NOT NULL DEFAULT 1,
    glossary_digest TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS synonym_edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch_id TEXT NOT NULL,
    term_a TEXT NOT NULL,
    term_b TEXT NOT NULL,
    lang_a TEXT NOT NULL,
    lang_b TEXT NOT NULL,
    weight REAL NOT NULL,
    hs_hint TEXT NOT NULL,
    UNIQUE(epoch_id, term_a, term_b, hs_hint)
);

CREATE TABLE IF NOT EXISTS synset_members (
    epoch_id TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    surface_term TEXT NOT NULL,
    lang TEXT NOT NULL,
    synset_id TEXT NOT NULL,
    canonical_term TEXT NOT NULL,
    hs_hints_json TEXT NOT NULL,
    PRIMARY KEY (epoch_id, normalized_term)
);

CREATE TABLE IF NOT EXISTS hs_headings (
    epoch_id TEXT NOT NULL,
    hs_code TEXT NOT NULL,
    title_zh TEXT NOT NULL,
    title_en TEXT NOT NULL,
    duty_rate REAL NOT NULL,
    keywords_json TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    max_weight_kg REAL,
    max_voltage_v REAL,
    PRIMARY KEY (epoch_id, hs_code)
);

CREATE TABLE IF NOT EXISTS expansion_cache (
    cache_key TEXT PRIMARY KEY,
    normalized_query TEXT NOT NULL,
    epoch_id TEXT NOT NULL,
    glossary_revision INTEGER NOT NULL,
    glossary_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    lattice_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS trace_receipts (
    trace_id TEXT PRIMARY KEY,
    declaration_id TEXT NOT NULL,
    raw_query TEXT NOT NULL,
    active_epoch_id TEXT NOT NULL,
    epoch_lock_version INTEGER NOT NULL,
    glossary_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    decision TEXT NOT NULL,
    top_hs_code TEXT,
    calibrated_confidence REAL NOT NULL,
    proof_consistent INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS epoch_audit_log (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch_id TEXT NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT NOT NULL,
    to_status TEXT NOT NULL,
    lock_version INTEGER NOT NULL,
    detail_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_synset_epoch_id ON synset_members(epoch_id, synset_id);
CREATE INDEX IF NOT EXISTS idx_cache_query ON expansion_cache(normalized_query);
CREATE INDEX IF NOT EXISTS idx_trace_epoch ON trace_receipts(active_epoch_id);
"""


class TariffVault:
    """线程安全的 SQLite WAL 持久层，承载词典纪元、同义等价类、HS 倒排、扩展缓存与追踪单。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_schema()
            self._conn.commit()

    def _migrate_schema(self) -> None:
        """为既有数据库文件补齐物理上限列（幂等 ALTER），兼容历史快照升级。"""
        existing_cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(hs_headings)").fetchall()
        }
        if "max_weight_kg" not in existing_cols:
            self._conn.execute("ALTER TABLE hs_headings ADD COLUMN max_weight_kg REAL")
        if "max_voltage_v" not in existing_cols:
            self._conn.execute("ALTER TABLE hs_headings ADD COLUMN max_voltage_v REAL")

    def journal_mode(self) -> str:
        """返回当前 SQLite 日志模式（文件数据库下为 wal）。"""
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """提供串行化事务上下文，确保多表更新与乐观锁原子提交。"""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """执行只读查询并返回字典行列表。"""
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        """执行只读单行查询。"""
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        """在自动事务内执行单条 DML 语句并返回受影响行数。"""
        with self.transaction() as conn:
            cur = conn.execute(sql, params)
            return int(cur.rowcount)

    def get_active_epoch_row(self) -> dict[str, Any] | None:
        """读取当前状态为 ACTIVE 的税则纪元行。"""
        return self.query_one(
            "SELECT * FROM tariff_epochs WHERE status = 'ACTIVE' ORDER BY updated_at DESC LIMIT 1"
        )

    def get_epoch_row(self, epoch_id: str) -> dict[str, Any] | None:
        """按纪元编号读取税则纪元元数据。"""
        return self.query_one("SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,))

    def list_epoch_rows(self) -> list[dict[str, Any]]:
        """列出全部税则纪元，按生效起点升序排列。"""
        return self.query_all("SELECT * FROM tariff_epochs ORDER BY effective_from ASC, epoch_id ASC")

    def list_headings_for_epoch(self, epoch_id: str) -> list[dict[str, Any]]:
        """读取指定纪元下的全部 HS 税目记录。"""
        return self.query_all(
            "SELECT * FROM hs_headings WHERE epoch_id = ? ORDER BY hs_code ASC",
            (epoch_id,),
        )

    def upsert_headings(self, epoch_id: str, headings: list[dict[str, Any]]) -> int:
        """批量写入或更新指定税则纪元的 HS 税目目录。"""
        with self.transaction() as conn:
            for item in headings:
                conn.execute(
                    """
                    INSERT INTO hs_headings (
                        epoch_id, hs_code, title_zh, title_en, duty_rate,
                        keywords_json, vector_json, max_weight_kg, max_voltage_v
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(epoch_id, hs_code) DO UPDATE SET
                        title_zh = excluded.title_zh,
                        title_en = excluded.title_en,
                        duty_rate = excluded.duty_rate,
                        keywords_json = excluded.keywords_json,
                        vector_json = excluded.vector_json,
                        max_weight_kg = excluded.max_weight_kg,
                        max_voltage_v = excluded.max_voltage_v
                    """,
                    (
                        epoch_id,
                        str(item["hs_code"]),
                        str(item["title_zh"]),
                        str(item["title_en"]),
                        float(item.get("duty_rate", 0.0)),
                        json.dumps(list(item.get("keywords", [])), ensure_ascii=False),
                        json.dumps([float(v) for v in item.get("vector", [])]),
                        _optional_float(item.get("max_weight_kg")),
                        _optional_float(item.get("max_voltage_v")),
                    ),
                )
        return len(headings)

    def copy_epoch_payload(self, source_epoch_id: str, target_epoch_id: str) -> dict[str, int]:
        """从基线纪元继承税目目录与同义边到新纪元，供年度增量发布复用。"""
        with self.transaction() as conn:
            cur_h = conn.execute(
                """
                INSERT OR IGNORE INTO hs_headings (
                    epoch_id, hs_code, title_zh, title_en, duty_rate,
                    keywords_json, vector_json, max_weight_kg, max_voltage_v
                )
                SELECT ?, hs_code, title_zh, title_en, duty_rate,
                       keywords_json, vector_json, max_weight_kg, max_voltage_v
                FROM hs_headings WHERE epoch_id = ?
                """,
                (target_epoch_id, source_epoch_id),
            )
            cur_e = conn.execute(
                """
                INSERT OR IGNORE INTO synonym_edges (
                    epoch_id, term_a, term_b, lang_a, lang_b, weight, hs_hint
                )
                SELECT ?, term_a, term_b, lang_a, lang_b, weight, hs_hint
                FROM synonym_edges WHERE epoch_id = ?
                """,
                (target_epoch_id, source_epoch_id),
            )
            return {"copied_headings": int(cur_h.rowcount), "copied_edges": int(cur_e.rowcount)}

    def record_audit_event(
        self,
        epoch_id: str,
        action: str,
        from_status: str,
        to_status: str,
        lock_version: int,
        detail: dict[str, Any],
    ) -> None:
        """记录税则纪元变更审计事件。"""
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO epoch_audit_log (
                    epoch_id, action, from_status, to_status, lock_version, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    epoch_id,
                    action,
                    from_status,
                    to_status,
                    lock_version,
                    json.dumps(detail, ensure_ascii=False, sort_keys=True),
                    utc_now_iso(),
                ),
            )

    def list_audit_events(self, epoch_id: str | None = None) -> list[dict[str, Any]]:
        """查询纪元变更审计日志。"""
        if epoch_id:
            return self.query_all(
                "SELECT * FROM epoch_audit_log WHERE epoch_id = ? ORDER BY event_id ASC",
                (epoch_id,),
            )
        return self.query_all("SELECT * FROM epoch_audit_log ORDER BY event_id ASC")

    def close(self) -> None:
        """关闭 SQLite 连接。"""
        with self._lock:
            self._conn.close()
