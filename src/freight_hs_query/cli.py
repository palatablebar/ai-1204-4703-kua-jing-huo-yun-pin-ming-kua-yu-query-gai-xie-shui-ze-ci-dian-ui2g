"""CLI 入口与端到端编排运行时：支持 demo、degraded、activate-epoch、rewrite 与 trace 子命令。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from freight_hs_query.ambiguity_gate.service import AmbiguityGateService
from freight_hs_query.bilingual_expand.contracts import ExpansionConfig
from freight_hs_query.bilingual_expand.service import BilingualExpandService
from freight_hs_query.core.tariff_vault import TariffVault, load_policy_config
from freight_hs_query.customs_trace.service import CustomsTraceService
from freight_hs_query.effective_epoch.contracts import (
    EpochNotFoundError,
    EpochOverlapConflictError,
    StaleVersionError,
)
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.heading_ranker.service import HeadingRankerService
from freight_hs_query.tariff_glossary.contracts import SynonymEdge
from freight_hs_query.tariff_glossary.service import TariffGlossaryService
from freight_hs_query.token_offsets.contracts import SpecFact
from freight_hs_query.token_offsets.service import TokenOffsetService
from freight_hs_query.token_offsets.span_tokenizer import spec_fact_from_value


def locate_project_root() -> Path:
    """定位项目根目录，用于查找 configs/ 与 sample_data/。"""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "sample_data").is_dir() or (candidate / "configs").is_dir():
        return candidate
    return Path.cwd()


class FreightHsRuntime:
    """组装 M1..M7 全部服务门面并管理 SQLite WAL 生命周期与样例税则初始化。"""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path | None = None,
    ) -> None:
        self.project_root = locate_project_root()
        resolved_policy = policy_path or (self.project_root / "configs" / "customs_policy.json")
        self.policy = load_policy_config(resolved_policy)
        self.vault = TariffVault(db_path)

        self.token_service = TokenOffsetService(self.policy)
        self.glossary_service = TariffGlossaryService(self.vault)
        self.epoch_service = EffectiveEpochService(self.vault)
        self.expand_service = BilingualExpandService(
            vault=self.vault,
            token_service=self.token_service,
            glossary_service=self.glossary_service,
            epoch_service=self.epoch_service,
            policy=self.policy,
        )
        self.ranker_service = HeadingRankerService(self.vault, self.policy)
        self.gate_service = AmbiguityGateService(self.policy)
        self.trace_service = CustomsTraceService(self.vault)

    def seed_from_sample_data(self, sample_dir: Path | None = None) -> dict[str, Any]:
        """加载 2025 基线税则、2026 预发布税则包及校准基准样本（幂等初始化）。"""
        base_dir = sample_dir or (self.project_root / "sample_data")
        catalog_path = base_dir / "hs_catalog_2025.json"
        pack_path = base_dir / "tariff_epoch_2026_pack.json"
        calib_path = base_dir / "calibration_benchmark.json"

        summary: dict[str, Any] = {"seeded_epochs": []}
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        ep_2025 = catalog["epoch"]
        ep_2025_id = str(ep_2025["epoch_id"])

        if self.vault.get_epoch_row(ep_2025_id) is None:
            reg_2025 = self.epoch_service.register_epoch(
                epoch_id=ep_2025_id,
                label=str(ep_2025["label"]),
                effective_from=str(ep_2025["effective_from"]),
                effective_until=ep_2025.get("effective_until"),
                notes=str(ep_2025.get("notes", "")),
                initial_status="STAGED",
            )
            edges_2025 = [
                SynonymEdge(
                    term_a=row[0],
                    term_b=row[1],
                    lang_a=row[2],
                    lang_b=row[3],
                    weight=float(row[4]),
                    hs_hint=row[5],
                )
                for row in catalog["synonym_edges"]
            ]
            self.glossary_service.ingest_edges(ep_2025_id, edges_2025, replace_existing=True)
            self.vault.upsert_headings(ep_2025_id, catalog["headings"])
            self.epoch_service.activate_epoch(ep_2025_id, expected_version=reg_2025.epoch.lock_version)
            summary["seeded_epochs"].append(ep_2025_id)

        if pack_path.is_file():
            pack = json.loads(pack_path.read_text(encoding="utf-8"))
            ep_2026 = pack["epoch"]
            ep_2026_id = str(ep_2026["epoch_id"])
            if self.vault.get_epoch_row(ep_2026_id) is None:
                self.epoch_service.register_epoch(
                    epoch_id=ep_2026_id,
                    label=str(ep_2026["label"]),
                    effective_from=str(ep_2026["effective_from"]),
                    effective_until=ep_2026.get("effective_until"),
                    notes=str(ep_2026.get("notes", "")),
                    initial_status="STAGED",
                )
                self.vault.copy_epoch_payload(ep_2025_id, ep_2026_id)
                added_edges = [
                    SynonymEdge(
                        term_a=row[0],
                        term_b=row[1],
                        lang_a=row[2],
                        lang_b=row[3],
                        weight=float(row[4]),
                        hs_hint=row[5],
                    )
                    for row in pack["added_synonym_edges"]
                ]
                self.glossary_service.ingest_edges(ep_2026_id, added_edges, replace_existing=False)
                self.vault.upsert_headings(ep_2026_id, pack["added_headings"])
                summary["seeded_epochs"].append(ep_2026_id)

        if calib_path.is_file():
            calib_data = json.loads(calib_path.read_text(encoding="utf-8"))
            fit_report = self.gate_service.fit_and_apply_temperature(calib_data["validation_samples"])
            summary["calibration_fit"] = fit_report.to_dict()

        return summary

    def process_declaration(
        self,
        raw_query: str,
        declaration_id: str = "DEC-ADHOC",
        expansion_config: ExpansionConfig | None = None,
        prefilled_hs_code: str | None = None,
        prefilled_weight_kg: float | None = None,
        prefilled_voltage_v: float | None = None,
        prefilled_hs_codes: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """执行完整链路：切分偏移 -> 纪元绑定双语扩展 -> 异构融合排序 -> 校准拒识 -> 追踪单落库。

        支持报关单货主预填税号与重量/电压规格：预填税号仅作排序提速信号且须与品名主判核对，
        预填重量/电压参与税目物理上限核验，越限候选降级并失去高置信排位资格。
        """
        active_epoch = self.epoch_service.get_active_epoch()
        prefill_codes = self._normalize_prefill_codes(prefilled_hs_code, prefilled_hs_codes)
        prefill_specs = self._build_prefill_specs(prefilled_weight_kg, prefilled_voltage_v)

        token_result, lattice = self.expand_service.expand_query(
            raw_query=raw_query,
            config=expansion_config,
            epoch=active_epoch,
            prefill_specs=prefill_specs,
            prefilled_hs_codes=prefill_codes,
        )
        ranking = self.ranker_service.rank_for_lattice(lattice)
        gate_decision = self.gate_service.evaluate_ranking(ranking)
        receipt = self.trace_service.record_trace(
            declaration_id=declaration_id,
            token_result=token_result,
            active_epoch=active_epoch,
            lattice=lattice,
            ranking=ranking,
            gate_decision=gate_decision,
        )
        return {
            "trace_id": receipt.trace_id,
            "declaration_id": declaration_id,
            "active_epoch": active_epoch.to_dict(),
            "tokenization": token_result.to_dict(),
            "prefilled_codes": list(prefill_codes),
            "expansion_lattice": lattice.to_dict(),
            "ranking": ranking.to_dict(),
            "gate_decision": gate_decision.to_dict(),
            "trace_receipt": receipt.to_dict(),
        }

    @staticmethod
    def _normalize_prefill_codes(
        prefilled_hs_code: str | None,
        prefilled_hs_codes: tuple[str, ...] | list[str] | None,
    ) -> tuple[str, ...]:
        """聚合单值预填税号与列表形式预填税号，去空去重后返回有序元组。"""
        collected: list[str] = []
        if prefilled_hs_code:
            collected.append(str(prefilled_hs_code))
        if prefilled_hs_codes:
            collected.extend(str(code) for code in prefilled_hs_codes)
        normalized = sorted({code.strip() for code in collected if code and code.strip()})
        return tuple(normalized)

    @staticmethod
    def _build_prefill_specs(
        prefilled_weight_kg: float | None,
        prefilled_voltage_v: float | None,
    ) -> tuple[SpecFact, ...]:
        """将报关单预填重量（千克）与电压（伏）转换为统一物理单位的结构化规格事实。"""
        specs: list[SpecFact] = []
        if prefilled_weight_kg is not None:
            specs.append(spec_fact_from_value("weight", float(prefilled_weight_kg), "kg", source="prefill"))
        if prefilled_voltage_v is not None:
            specs.append(spec_fact_from_value("voltage", float(prefilled_voltage_v), "v", source="prefill"))
        return tuple(specs)

    def close(self) -> None:
        self.vault.close()


def run_demo_scenario(db_path: str | Path) -> dict[str, Any]:
    """端到端演示：基线税则检索、缓存命中、重叠窗拦截、纪元切换传播与旧缓存失效重算。"""
    runtime = FreightHsRuntime(db_path=db_path)
    try:
        seed_info = runtime.seed_from_sample_data()
        sample_dir = runtime.project_root / "sample_data"
        catalog = json.loads((sample_dir / "hs_catalog_2025.json").read_text(encoding="utf-8"))
        pack = json.loads((sample_dir / "tariff_epoch_2026_pack.json").read_text(encoding="utf-8"))

        baseline_results: list[dict[str, Any]] = []
        for item in catalog["sample_queries"]:
            res = runtime.process_declaration(item["query"], declaration_id=item["declaration_id"])
            baseline_results.append(
                {
                    "declaration_id": item["declaration_id"],
                    "expected_hs": item["expected_hs"],
                    "recommended_hs": res["gate_decision"]["recommended_hs_code"],
                    "decision": res["gate_decision"]["decision"],
                    "calibrated_confidence": res["gate_decision"]["calibrated_confidence"],
                    "cache_status": res["expansion_lattice"]["cache_status"],
                    "trace_id": res["trace_id"],
                }
            )

        # 重复查询验证缓存命中
        first_q = pack["transition_queries"][0]
        before_switch_first = runtime.process_declaration(first_q["query"], declaration_id="DEC-PRE-2026-1")
        before_switch_repeat = runtime.process_declaration(first_q["query"], declaration_id="DEC-PRE-2026-2")

        # 验证重叠窗口冲突标记（TRAP-25）
        conflict_probe = pack["overlapping_conflict_probe"]
        if runtime.vault.get_epoch_row(conflict_probe["epoch_id"]) is None:
            conflict_res = runtime.epoch_service.register_epoch(
                epoch_id=conflict_probe["epoch_id"],
                label=conflict_probe["label"],
                effective_from=conflict_probe["effective_from"],
                effective_until=conflict_probe["effective_until"],
                notes=conflict_probe["notes"],
            )
            conflict_report = conflict_res.to_dict()
        else:
            existing_conf = runtime.epoch_service.get_epoch(conflict_probe["epoch_id"])
            conflict_report = {"epoch": existing_conf.to_dict(), "has_conflict": True}

        # 激活 2026 纪元并验证缓存自动失效重算（TRAP-54）
        ep_2026 = runtime.epoch_service.get_epoch("HS-2026-CN")
        if ep_2026.status != "ACTIVE":
            ep_2026 = runtime.epoch_service.activate_epoch("HS-2026-CN", expected_version=ep_2026.lock_version)

        after_switch = runtime.process_declaration(first_q["query"], declaration_id="DEC-POST-2026-1")
        sic_q = pack["transition_queries"][1]
        sic_result = runtime.process_declaration(sic_q["query"], declaration_id=sic_q["declaration_id"])

        return {
            "mode": "demo",
            "db_path": str(db_path),
            "journal_mode": runtime.vault.journal_mode(),
            "seed_info": seed_info,
            "baseline_queries": baseline_results,
            "epoch_transition_probe": {
                "query": first_q["query"],
                "pre_2026_first_cache": before_switch_first["expansion_lattice"]["cache_status"],
                "pre_2026_repeat_cache": before_switch_repeat["expansion_lattice"]["cache_status"],
                "pre_2026_top_hs": before_switch_repeat["gate_decision"]["top_candidate_hs_code"],
                "post_2026_cache": after_switch["expansion_lattice"]["cache_status"],
                "post_2026_invalidated_entries": after_switch["expansion_lattice"]["invalidated_entries"],
                "post_2026_recommended_hs": after_switch["gate_decision"]["recommended_hs_code"],
                "sic_2026_recommended_hs": sic_result["gate_decision"]["recommended_hs_code"],
            },
            "overlap_conflict_probe": conflict_report,
            "trace_integrity": runtime.trace_service.summarize_epoch_integrity(),
        }
    finally:
        runtime.close()


def run_degraded_scenario(db_path: str | Path) -> dict[str, Any]:
    """脏数据与降级场景验证：组合字符偏移、高歧义竞争、OOD 新品名与空串显式拒识。"""
    runtime = FreightHsRuntime(db_path=db_path)
    try:
        runtime.seed_from_sample_data()
        dirty_path = runtime.project_root / "sample_data" / "dirty_degraded_queries.json"
        dirty_pack = json.loads(dirty_path.read_text(encoding="utf-8"))

        outcomes: list[dict[str, Any]] = []
        for case in dirty_pack["cases"]:
            res = runtime.process_declaration(case["query"], declaration_id=case["case_id"])
            outcomes.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "offsets_verified": res["tokenization"]["offsets_verified"],
                    "combining_clusters_preserved": res["tokenization"]["combining_clusters_preserved"],
                    "fullwidth_tokens_normalized": res["tokenization"]["fullwidth_tokens_normalized"],
                    "decision": res["gate_decision"]["decision"],
                    "requires_manual_review": res["gate_decision"]["requires_manual_review"],
                    "recommended_hs_code": res["gate_decision"]["recommended_hs_code"],
                    "top_candidate_hs_code": res["gate_decision"]["top_candidate_hs_code"],
                    "ood_flagged": res["gate_decision"]["ood_flagged"],
                    "rejection_reasons": res["gate_decision"]["rejection_reasons"],
                    "trace_id": res["trace_id"],
                }
            )
        return {
            "mode": "degraded",
            "db_path": str(db_path),
            "total_cases": len(outcomes),
            "cases": outcomes,
            "trace_integrity": runtime.trace_service.summarize_epoch_integrity(),
        }
    finally:
        runtime.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="freight-hs-query",
        description="跨境货运品名跨语查询改写与税则词典生效系统 CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("FREIGHT_HS_DB", ":memory:"),
        help="SQLite WAL 数据库路径（默认 :memory:）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="运行完整端到端演示（含 2025->2026 税则纪元切换与缓存失效证明）")
    sub.add_parser("degraded", help="运行脏数据/高歧义/OOD 未知品名显式拒识降级场景")

    p_act = sub.add_parser("activate-epoch", help="带乐观锁激活或回滚税则纪元")
    p_act.add_argument("--epoch-id", required=True, help="目标税则纪元编号")
    p_act.add_argument("--expected-version", required=True, type=int, help="乐观锁期望版本号")
    p_act.add_argument("--rollback", action="store_true", help="按回滚模式恢复目标历史纪元")

    p_rew = sub.add_parser("rewrite", help="执行单条报关品名跨语改写、税目排序与校准门控")
    p_rew.add_argument("--query", required=True, help="原始报关品名查询文本")
    p_rew.add_argument("--declaration-id", default="DEC-CLI-001", help="报关单编号")
    p_rew.add_argument("--seed", action="store_true", help="若库为空则自动导入内置样例税则")
    p_rew.add_argument("--prefilled-hs-code", help="货主预填税号（仅作提速信号，须与品名主判核对）")
    p_rew.add_argument("--weight-kg", type=float, help="报关单预填重量（千克），用于税目物理上限核验")
    p_rew.add_argument("--voltage-v", type=float, help="报关单预填电压（伏），用于税目物理上限核验")

    p_tr = sub.add_parser("trace", help="查询持久化的报关检索追踪单与纪元传播一致性统计")
    p_tr.add_argument("--trace-id", help="指定追踪单编号")
    p_tr.add_argument("--epoch-id", help="按税则纪元过滤")
    p_tr.add_argument("--decision", help="按门控结论过滤（AUTO_PASS / MANUAL_REVIEW）")
    p_tr.add_argument("--limit", type=int, default=20, help="返回条数上限")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = run_demo_scenario(args.db)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        output = run_degraded_scenario(args.db)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    runtime = FreightHsRuntime(db_path=args.db)
    try:
        if args.command == "activate-epoch":
            try:
                if args.rollback:
                    ep = runtime.epoch_service.rollback_to_epoch(
                        target_epoch_id=args.epoch_id,
                        expected_version=args.expected_version,
                    )
                else:
                    ep = runtime.epoch_service.activate_epoch(
                        epoch_id=args.epoch_id,
                        expected_version=args.expected_version,
                    )
                purged = runtime.expand_service.purge_stale_caches()
                print(
                    json.dumps(
                        {"status": "ok", "active_epoch": ep.to_dict(), "purged_stale_cache": purged},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            except (EpochNotFoundError, EpochOverlapConflictError, StaleVersionError) as exc:
                print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2))
                return 2

        if args.command == "rewrite":
            if args.seed or runtime.vault.get_active_epoch_row() is None:
                runtime.seed_from_sample_data()
            result = runtime.process_declaration(
                args.query,
                declaration_id=args.declaration_id,
                prefilled_hs_code=args.prefilled_hs_code,
                prefilled_weight_kg=args.weight_kg,
                prefilled_voltage_v=args.voltage_v,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "trace":
            if args.trace_id:
                rec = runtime.trace_service.get_trace(args.trace_id)
                if rec is None:
                    print(json.dumps({"status": "not_found", "trace_id": args.trace_id}, ensure_ascii=False))
                    return 1
                print(json.dumps(rec, ensure_ascii=False, indent=2))
                return 0
            listing = runtime.trace_service.list_traces(
                epoch_id=args.epoch_id,
                decision=args.decision,
                limit=args.limit,
            )
            summary = runtime.trace_service.summarize_epoch_integrity()
            print(json.dumps({"summary": summary, "traces": listing}, ensure_ascii=False, indent=2))
            return 0
    finally:
        runtime.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
