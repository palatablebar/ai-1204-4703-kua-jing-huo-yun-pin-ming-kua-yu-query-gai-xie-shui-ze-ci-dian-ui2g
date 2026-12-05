"""M7 服务门面：构建、持久化并检索跨模块报关追踪单与纪元传播审计统计。"""

from __future__ import annotations

import json
from typing import Any

from freight_hs_query.ambiguity_gate.contracts import GateDecision
from freight_hs_query.bilingual_expand.contracts import ExpansionLattice
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.customs_trace.contracts import CustomsTraceReceipt
from freight_hs_query.customs_trace.provenance_builder import ProvenanceBuilder
from freight_hs_query.effective_epoch.contracts import EpochRecord
from freight_hs_query.heading_ranker.contracts import RankingResult
from freight_hs_query.token_offsets.contracts import TokenizationResult


class CustomsTraceService:
    """报关查询追踪单生成、SQLite 持久化与跨纪元审计检索服务。"""

    def __init__(self, vault: TariffVault) -> None:
        self.vault = vault
        self._builder = ProvenanceBuilder()

    def record_trace(
        self,
        declaration_id: str,
        token_result: TokenizationResult,
        active_epoch: EpochRecord,
        lattice: ExpansionLattice,
        ranking: RankingResult,
        gate_decision: GateDecision,
    ) -> CustomsTraceReceipt:
        """构建跨模块追踪单并持久化至 SQLite trace_receipts 表。"""
        receipt = self._builder.build_receipt(
            declaration_id=declaration_id,
            token_result=token_result,
            active_epoch=active_epoch,
            lattice=lattice,
            ranking=ranking,
            gate_decision=gate_decision,
        )
        with self.vault.transaction() as conn:
            conn.execute(
                """
                INSERT INTO trace_receipts (
                    trace_id, declaration_id, raw_query, active_epoch_id,
                    epoch_lock_version, glossary_digest, config_digest,
                    decision, top_hs_code, calibrated_confidence,
                    proof_consistent, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.trace_id,
                    receipt.declaration_id,
                    receipt.raw_query,
                    receipt.epoch_proof.active_epoch_id,
                    receipt.epoch_proof.epoch_lock_version,
                    receipt.epoch_proof.active_glossary_digest,
                    receipt.epoch_proof.lattice_config_digest,
                    receipt.decision,
                    receipt.top_candidate_hs_code,
                    receipt.calibrated_confidence,
                    1 if receipt.epoch_proof.is_consistent else 0,
                    json.dumps(receipt.to_dict(), ensure_ascii=False, sort_keys=True),
                    receipt.created_at,
                ),
            )
        return receipt

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """按追踪单号检索持久化 JSON 详情。"""
        row = self.vault.query_one(
            "SELECT payload_json FROM trace_receipts WHERE trace_id = ?",
            (trace_id,),
        )
        if row is None:
            return None
        return json.loads(str(row["payload_json"]))

    def list_traces(
        self,
        epoch_id: str | None = None,
        decision: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """按条件检索最近持久化的报关检索追踪单摘要列表。"""
        clauses: list[str] = []
        params: list[Any] = []
        if epoch_id:
            clauses.append("active_epoch_id = ?")
            params.append(epoch_id)
        if decision:
            clauses.append("decision = ?")
            params.append(decision)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        rows = self.vault.query_all(
            f"""
            SELECT trace_id, declaration_id, raw_query, active_epoch_id,
                   epoch_lock_version, glossary_digest, config_digest,
                   decision, top_hs_code, calibrated_confidence,
                   proof_consistent, created_at
            FROM trace_receipts
            {where_sql}
            ORDER BY rowid DESC
            LIMIT ?
            """,
            tuple(params),
        )
        return rows

    def summarize_epoch_integrity(self) -> dict[str, Any]:
        """汇总全部持久化追踪单的跨模块纪元一致性、自动放行率与转人工复核统计。"""
        rows = self.vault.query_all(
            """
            SELECT active_epoch_id,
                   COUNT(*) AS total,
                   SUM(CASE WHEN decision = 'AUTO_PASS' THEN 1 ELSE 0 END) AS auto_pass,
                   SUM(CASE WHEN decision = 'MANUAL_REVIEW' THEN 1 ELSE 0 END) AS manual_review,
                   SUM(CASE WHEN proof_consistent = 1 THEN 1 ELSE 0 END) AS proof_ok
            FROM trace_receipts
            GROUP BY active_epoch_id
            ORDER BY active_epoch_id ASC
            """
        )
        total = sum(int(r["total"]) for r in rows)
        proof_ok = sum(int(r["proof_ok"]) for r in rows)
        return {
            "total_traces": total,
            "all_proofs_consistent": total == proof_ok,
            "by_epoch": rows,
        }
