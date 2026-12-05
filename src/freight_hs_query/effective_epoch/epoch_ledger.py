"""税则生效时间窗重叠检测与乐观锁原子版本账本引擎（TRAP-25 / TRAP-26）。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from freight_hs_query.core.tariff_vault import TariffVault, utc_now_iso
from freight_hs_query.effective_epoch.contracts import (
    EpochNotFoundError,
    EpochOverlapConflictError,
    EpochRecord,
    EpochRegistrationResult,
    InvalidEpochWindowError,
    StaleVersionError,
    WindowOverlapConflict,
)

BLOCKING_WINDOW_STATUSES = frozenset({"ACTIVE", "STAGED", "RETIRED"})


def parse_utc_timestamp(ts: str) -> datetime:
    """解析 ISO-8601 UTC 时间戳并强制附带 UTC 时区。"""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise InvalidEpochWindowError(f"Invalid ISO-8601 timestamp: {ts}") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_half_open_overlap(
    start_a: datetime,
    end_a: datetime | None,
    start_b: datetime,
    end_b: datetime | None,
) -> tuple[datetime, datetime | None] | None:
    """判断半开区间 [start_a, end_a) 与 [start_b, end_b) 是否存在真重叠（边界贴合不冲突）。"""
    overlap_start = max(start_a, start_b)
    if end_a is None and end_b is None:
        overlap_end = None
    elif end_a is None:
        overlap_end = end_b
    elif end_b is None:
        overlap_end = end_a
    else:
        overlap_end = min(end_a, end_b)

    if overlap_end is not None and overlap_start >= overlap_end:
        return None
    return overlap_start, overlap_end


def row_to_epoch(row: dict[str, Any]) -> EpochRecord:
    return EpochRecord(
        epoch_id=str(row["epoch_id"]),
        label=str(row["label"]),
        effective_from=str(row["effective_from"]),
        effective_until=str(row["effective_until"]) if row["effective_until"] is not None else None,
        status=str(row["status"]),
        lock_version=int(row["lock_version"]),
        glossary_revision=int(row["glossary_revision"]),
        glossary_digest=str(row["glossary_digest"]),
        notes=str(row["notes"]),
        updated_at=str(row["updated_at"]),
    )


class EpochLedger:
    """管理 SQLite 中税则纪元的生效窗冲突检测、乐观锁更新与原子生效切换。"""

    def __init__(self, vault: TariffVault) -> None:
        self.vault = vault

    def detect_overlaps(
        self,
        candidate_epoch_id: str,
        effective_from: str,
        effective_until: str | None,
    ) -> tuple[WindowOverlapConflict, ...]:
        """校验候选生效窗与既有纪元的半开区间重叠（TRAP-25）。"""
        cand_start = parse_utc_timestamp(effective_from)
        cand_end = parse_utc_timestamp(effective_until) if effective_until is not None else None
        if cand_end is not None and cand_start >= cand_end:
            raise InvalidEpochWindowError(
                f"effective_from ({effective_from}) must be strictly earlier than effective_until ({effective_until})"
            )

        conflicts: list[WindowOverlapConflict] = []
        for row in self.vault.list_epoch_rows():
            existing_id = str(row["epoch_id"])
            if existing_id == candidate_epoch_id:
                continue
            if str(row["status"]) not in BLOCKING_WINDOW_STATUSES:
                continue
            ex_start = parse_utc_timestamp(str(row["effective_from"]))
            ex_end = (
                parse_utc_timestamp(str(row["effective_until"]))
                if row["effective_until"] is not None
                else None
            )
            overlap = compute_half_open_overlap(cand_start, cand_end, ex_start, ex_end)
            if overlap is not None:
                ov_start, ov_end = overlap
                conflicts.append(
                    WindowOverlapConflict(
                        candidate_epoch_id=candidate_epoch_id,
                        existing_epoch_id=existing_id,
                        overlap_start=format_utc_timestamp(ov_start),
                        overlap_end=format_utc_timestamp(ov_end) if ov_end is not None else None,
                    )
                )
        return tuple(conflicts)

    def register(
        self,
        epoch_id: str,
        label: str,
        effective_from: str,
        effective_until: str | None = None,
        notes: str = "",
        initial_status: str = "STAGED",
    ) -> EpochRegistrationResult:
        """登记新税则纪元；若生效窗与既有纪元重叠则标记为 CONFLICT_OVERLAP。"""
        start_dt = parse_utc_timestamp(effective_from)
        end_dt = parse_utc_timestamp(effective_until) if effective_until is not None else None
        if end_dt is not None and start_dt >= end_dt:
            raise InvalidEpochWindowError("effective_from must precede effective_until")

        norm_from = format_utc_timestamp(start_dt)
        norm_until = format_utc_timestamp(end_dt) if end_dt is not None else None
        conflicts = self.detect_overlaps(epoch_id, norm_from, norm_until)
        final_status = "CONFLICT_OVERLAP" if conflicts else initial_status
        now = utc_now_iso()

        with self.vault.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tariff_epochs (
                    epoch_id, label, effective_from, effective_until,
                    status, lock_version, glossary_revision, glossary_digest, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, 1, 1, '', ?, ?)
                """,
                (epoch_id, label, norm_from, norm_until, final_status, notes, now),
            )
            row = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
            ).fetchone()

        self.vault.record_audit_event(
            epoch_id=epoch_id,
            action="REGISTER_EPOCH",
            from_status="NONE",
            to_status=final_status,
            lock_version=1,
            detail={"conflicts": [c.to_dict() for c in conflicts]},
        )
        assert row is not None
        return EpochRegistrationResult(
            epoch=row_to_epoch(dict(row)),
            has_conflict=bool(conflicts),
            conflicts=conflicts,
        )

    def update_metadata_optimistic(
        self,
        epoch_id: str,
        expected_version: int,
        label: str | None = None,
        notes: str | None = None,
        effective_until: str | None = None,
    ) -> EpochRecord:
        """带乐观锁版本号校验的纪元元数据更新，拒绝陈旧提交覆盖（TRAP-26）。"""
        now = utc_now_iso()
        with self.vault.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
            ).fetchone()
            if row is None:
                raise EpochNotFoundError(f"Epoch not found: {epoch_id}")
            actual_version = int(row["lock_version"])
            if actual_version != expected_version:
                raise StaleVersionError(epoch_id, expected_version, actual_version)

            new_label = label if label is not None else str(row["label"])
            new_notes = notes if notes is not None else str(row["notes"])
            new_until = row["effective_until"]
            if effective_until is not None:
                parsed_until = parse_utc_timestamp(effective_until)
                parsed_from = parse_utc_timestamp(str(row["effective_from"]))
                if parsed_from >= parsed_until:
                    raise InvalidEpochWindowError("effective_from must precede effective_until")
                new_until = format_utc_timestamp(parsed_until)
                overlaps = self.detect_overlaps(epoch_id, str(row["effective_from"]), new_until)
                if overlaps:
                    raise EpochOverlapConflictError(epoch_id, overlaps)

            cur = conn.execute(
                """
                UPDATE tariff_epochs
                SET label = ?, notes = ?, effective_until = ?,
                    lock_version = lock_version + 1, updated_at = ?
                WHERE epoch_id = ? AND lock_version = ?
                """,
                (new_label, new_notes, new_until, now, epoch_id, expected_version),
            )
            if cur.rowcount != 1:
                latest = conn.execute(
                    "SELECT lock_version FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
                ).fetchone()
                actual_v = int(latest["lock_version"]) if latest else -1
                raise StaleVersionError(epoch_id, expected_version, actual_v)
            updated = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
            ).fetchone()

        assert updated is not None
        record = row_to_epoch(dict(updated))
        self.vault.record_audit_event(
            epoch_id=epoch_id,
            action="UPDATE_METADATA",
            from_status=record.status,
            to_status=record.status,
            lock_version=record.lock_version,
            detail={"expected_version": expected_version, "notes": new_notes},
        )
        return record

    def activate_optimistic(self, epoch_id: str, expected_version: int) -> EpochRecord:
        """原子切换活跃税则纪元（校验无重叠冲突 + 乐观锁版本匹配）。"""
        now = utc_now_iso()
        with self.vault.transaction() as conn:
            target = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
            ).fetchone()
            if target is None:
                raise EpochNotFoundError(f"Epoch not found: {epoch_id}")
            actual_version = int(target["lock_version"])
            if actual_version != expected_version:
                raise StaleVersionError(epoch_id, expected_version, actual_version)
            if str(target["status"]) == "CONFLICT_OVERLAP":
                overlaps = self.detect_overlaps(
                    epoch_id,
                    str(target["effective_from"]),
                    str(target["effective_until"]) if target["effective_until"] is not None else None,
                )
                raise EpochOverlapConflictError(epoch_id, overlaps)

            prev_active = conn.execute(
                "SELECT epoch_id, status FROM tariff_epochs WHERE status = 'ACTIVE' AND epoch_id != ?",
                (epoch_id,),
            ).fetchall()
            for prev in prev_active:
                conn.execute(
                    """
                    UPDATE tariff_epochs
                    SET status = 'RETIRED', lock_version = lock_version + 1, updated_at = ?
                    WHERE epoch_id = ?
                    """,
                    (now, prev["epoch_id"]),
                )

            cur = conn.execute(
                """
                UPDATE tariff_epochs
                SET status = 'ACTIVE', lock_version = lock_version + 1, updated_at = ?
                WHERE epoch_id = ? AND lock_version = ?
                """,
                (now, epoch_id, expected_version),
            )
            if cur.rowcount != 1:
                raise StaleVersionError(epoch_id, expected_version, actual_version)
            refreshed = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (epoch_id,)
            ).fetchone()

        assert refreshed is not None
        record = row_to_epoch(dict(refreshed))
        self.vault.record_audit_event(
            epoch_id=epoch_id,
            action="ACTIVATE_EPOCH",
            from_status=str(target["status"]),
            to_status="ACTIVE",
            lock_version=record.lock_version,
            detail={"retired_epochs": [str(p["epoch_id"]) for p in prev_active]},
        )
        return record

    def rollback_to_epoch(self, target_epoch_id: str, expected_version: int) -> EpochRecord:
        """将当前活跃纪元回滚为 ROLLED_BACK 并重新激活目标历史纪元。"""
        now = utc_now_iso()
        with self.vault.transaction() as conn:
            target = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (target_epoch_id,)
            ).fetchone()
            if target is None:
                raise EpochNotFoundError(f"Epoch not found: {target_epoch_id}")
            actual_version = int(target["lock_version"])
            if actual_version != expected_version:
                raise StaleVersionError(target_epoch_id, expected_version, actual_version)
            if str(target["status"]) == "CONFLICT_OVERLAP":
                raise EpochOverlapConflictError(target_epoch_id, ())

            current_actives = conn.execute(
                "SELECT epoch_id FROM tariff_epochs WHERE status = 'ACTIVE' AND epoch_id != ?",
                (target_epoch_id,),
            ).fetchall()
            for cur_row in current_actives:
                conn.execute(
                    """
                    UPDATE tariff_epochs
                    SET status = 'ROLLED_BACK', lock_version = lock_version + 1, updated_at = ?
                    WHERE epoch_id = ?
                    """,
                    (now, cur_row["epoch_id"]),
                )

            cur = conn.execute(
                """
                UPDATE tariff_epochs
                SET status = 'ACTIVE', lock_version = lock_version + 1, updated_at = ?
                WHERE epoch_id = ? AND lock_version = ?
                """,
                (now, target_epoch_id, expected_version),
            )
            if cur.rowcount != 1:
                raise StaleVersionError(target_epoch_id, expected_version, actual_version)
            refreshed = conn.execute(
                "SELECT * FROM tariff_epochs WHERE epoch_id = ?", (target_epoch_id,)
            ).fetchone()

        assert refreshed is not None
        record = row_to_epoch(dict(refreshed))
        self.vault.record_audit_event(
            epoch_id=target_epoch_id,
            action="ROLLBACK_ACTIVATE",
            from_status=str(target["status"]),
            to_status="ACTIVE",
            lock_version=record.lock_version,
            detail={"rolled_back_epochs": [str(r["epoch_id"]) for r in current_actives]},
        )
        return record
