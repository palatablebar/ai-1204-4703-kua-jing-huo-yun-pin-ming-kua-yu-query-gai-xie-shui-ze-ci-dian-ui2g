"""跨模块税则纪元传播验证与追踪单摘要防篡改构造引擎。"""

from __future__ import annotations

import uuid

from freight_hs_query.ambiguity_gate.contracts import GateDecision
from freight_hs_query.bilingual_expand.contracts import ExpansionLattice
from freight_hs_query.core.tariff_vault import compute_digest, utc_now_iso
from freight_hs_query.customs_trace.contracts import (
    CustomsTraceReceipt,
    EpochPropagationProof,
    ExpansionEvidence,
)
from freight_hs_query.effective_epoch.contracts import EpochRecord
from freight_hs_query.heading_ranker.contracts import RankingResult
from freight_hs_query.token_offsets.contracts import TokenizationResult


class ProvenanceBuilder:
    """校验跨模块税则纪元一致性并构造可复核、带内容摘要的报关追踪单。"""

    def verify_epoch_propagation(
        self,
        active_epoch: EpochRecord,
        lattice: ExpansionLattice,
        ranking: RankingResult,
    ) -> EpochPropagationProof:
        """核验活跃纪元、扩展词图与税目排序三段链路是否严格绑定同一税则版本。"""
        drift_alerts: list[str] = []
        if lattice.epoch_id != active_epoch.epoch_id:
            drift_alerts.append(
                f"LATTICE_EPOCH_MISMATCH:{lattice.epoch_id}!={active_epoch.epoch_id}"
            )
        if ranking.epoch_id != active_epoch.epoch_id:
            drift_alerts.append(
                f"RANKER_EPOCH_MISMATCH:{ranking.epoch_id}!={active_epoch.epoch_id}"
            )
        if lattice.glossary_digest != active_epoch.glossary_digest:
            drift_alerts.append(
                f"GLOSSARY_DIGEST_MISMATCH:{lattice.glossary_digest}!={active_epoch.glossary_digest}"
            )
        if lattice.glossary_revision != active_epoch.glossary_revision:
            drift_alerts.append(
                f"GLOSSARY_REVISION_MISMATCH:{lattice.glossary_revision}!={active_epoch.glossary_revision}"
            )

        return EpochPropagationProof(
            active_epoch_id=active_epoch.epoch_id,
            epoch_lock_version=active_epoch.lock_version,
            active_glossary_revision=active_epoch.glossary_revision,
            active_glossary_digest=active_epoch.glossary_digest,
            lattice_epoch_id=lattice.epoch_id,
            lattice_glossary_digest=lattice.glossary_digest,
            lattice_config_digest=lattice.config_digest,
            lattice_cache_status=lattice.cache_status,
            ranker_epoch_id=ranking.epoch_id,
            is_consistent=len(drift_alerts) == 0,
            drift_alerts=tuple(drift_alerts),
        )

    def build_receipt(
        self,
        declaration_id: str,
        token_result: TokenizationResult,
        active_epoch: EpochRecord,
        lattice: ExpansionLattice,
        ranking: RankingResult,
        gate_decision: GateDecision,
    ) -> CustomsTraceReceipt:
        """组装完整追踪单并计算跨阶段防篡改摘要 proof_digest。"""
        epoch_proof = self.verify_epoch_propagation(active_epoch, lattice, ranking)
        expansion_evidence = ExpansionEvidence(
            offsets_verified=token_result.offsets_verified,
            token_count=len(token_result.spans),
            combining_clusters_preserved=token_result.combining_clusters_preserved,
            fullwidth_tokens_normalized=token_result.fullwidth_tokens_normalized,
            matched_synsets=lattice.matched_synsets,
            expanded_terms=lattice.lexical_terms,
            hs_hint_weights=dict(lattice.hs_hint_weights),
            spec_facts=tuple(
                fact.to_dict() for fact in lattice.spec_facts
            ),
            prefilled_hs_codes=lattice.prefilled_hs_codes,
            prefill_alignment=gate_decision.prefill_alignment,
            prefill_severe=gate_decision.prefill_severe,
            physical_disqualifications=gate_decision.physical_disqualifications,
        )

        cal_by_code = {
            c.hs_code: c.calibrated_probability for c in gate_decision.calibrated_candidates
        }
        top_candidates = tuple(
            {
                "rank": cand.rank,
                "hs_code": cand.hs_code,
                "title_zh": cand.title_zh,
                "title_en": cand.title_en,
                "duty_rate": cand.duty_rate,
                "bm25_score": round(cand.bm25_score, 6),
                "semantic_cosine": round(cand.semantic_cosine, 6),
                "fused_score": round(cand.fused_score, 6),
                "raw_probability": round(cand.raw_probability, 6),
                "calibrated_probability": round(cal_by_code.get(cand.hs_code, 0.0), 6),
                "matched_terms": list(cand.matched_terms),
            }
            for cand in ranking.candidates
        )

        # 若检测到跨模块纪元漂移，即使门控未拒绝也强制转为人工复核
        reasons = list(gate_decision.rejection_reasons)
        final_decision = gate_decision.decision
        final_manual = gate_decision.requires_manual_review
        final_recommended = gate_decision.recommended_hs_code
        if not epoch_proof.is_consistent:
            if "EPOCH_DRIFT_DETECTED" not in reasons:
                reasons.append("EPOCH_DRIFT_DETECTED")
            final_decision = "MANUAL_REVIEW"
            final_manual = True
            final_recommended = None
        # 预填税号与品名主判严重背离属于不可自动放行的硬约束，追踪单层再次兜底拦截
        if gate_decision.prefill_severe and final_decision != "MANUAL_REVIEW":
            if "PREFILL_NAME_SEVERE_DISAGREE" not in reasons:
                reasons.append("PREFILL_NAME_SEVERE_DISAGREE")
            final_decision = "MANUAL_REVIEW"
            final_manual = True
            final_recommended = None

        created_at = utc_now_iso()
        trace_id = f"TRC-{uuid.uuid4().hex[:12].upper()}"
        digest_input = {
            "trace_id": trace_id,
            "declaration_id": declaration_id,
            "normalized_query": token_result.normalized_query,
            "epoch_proof": epoch_proof.to_dict(),
            "decision": final_decision,
            "recommended_hs_code": final_recommended,
            "calibrated_confidence": round(gate_decision.calibrated_confidence, 6),
            "rejection_reasons": reasons,
        }
        proof_digest = compute_digest(digest_input)

        return CustomsTraceReceipt(
            trace_id=trace_id,
            declaration_id=declaration_id,
            raw_query=token_result.raw_text,
            normalized_query=token_result.normalized_query,
            created_at=created_at,
            epoch_proof=epoch_proof,
            expansion_evidence=expansion_evidence,
            decision=final_decision,
            requires_manual_review=final_manual,
            recommended_hs_code=final_recommended,
            top_candidate_hs_code=gate_decision.top_candidate_hs_code,
            calibrated_confidence=gate_decision.calibrated_confidence,
            top2_margin=gate_decision.top2_margin,
            normalized_entropy=gate_decision.normalized_entropy,
            rejection_reasons=tuple(reasons),
            top_candidates=top_candidates,
            proof_digest=proof_digest,
        )
