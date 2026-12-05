"""M7 公开数据契约：跨模块税则纪元传播证明、双语扩展证据与持久化报关追踪单。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EpochPropagationProof:
    """跨 effective_epoch -> bilingual_expand -> heading_ranker 的纪元一致性传播证明。"""

    active_epoch_id: str
    epoch_lock_version: int
    active_glossary_revision: int
    active_glossary_digest: str
    lattice_epoch_id: str
    lattice_glossary_digest: str
    lattice_config_digest: str
    lattice_cache_status: str
    ranker_epoch_id: str
    is_consistent: bool
    drift_alerts: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_epoch_id": self.active_epoch_id,
            "epoch_lock_version": self.epoch_lock_version,
            "active_glossary_revision": self.active_glossary_revision,
            "active_glossary_digest": self.active_glossary_digest,
            "lattice_epoch_id": self.lattice_epoch_id,
            "lattice_glossary_digest": self.lattice_glossary_digest,
            "lattice_config_digest": self.lattice_config_digest,
            "lattice_cache_status": self.lattice_cache_status,
            "ranker_epoch_id": self.ranker_epoch_id,
            "is_consistent": self.is_consistent,
            "drift_alerts": list(self.drift_alerts),
        }


@dataclass(frozen=True)
class ExpansionEvidence:
    """报关查询切分偏移自检与双语扩展词图关键证据摘要。"""

    offsets_verified: bool
    token_count: int
    combining_clusters_preserved: int
    fullwidth_tokens_normalized: int
    matched_synsets: tuple[str, ...]
    expanded_terms: tuple[str, ...]
    hs_hint_weights: dict[str, float]
    spec_facts: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    prefilled_hs_codes: tuple[str, ...] = field(default_factory=tuple)
    prefill_alignment: str = "ABSENT"
    prefill_severe: bool = False
    physical_disqualifications: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "offsets_verified": self.offsets_verified,
            "token_count": self.token_count,
            "combining_clusters_preserved": self.combining_clusters_preserved,
            "fullwidth_tokens_normalized": self.fullwidth_tokens_normalized,
            "matched_synsets": list(self.matched_synsets),
            "expanded_terms": list(self.expanded_terms),
            "hs_hint_weights": {k: round(v, 6) for k, v in sorted(self.hs_hint_weights.items())},
            "spec_facts": list(self.spec_facts),
            "prefilled_hs_codes": list(self.prefilled_hs_codes),
            "prefill_alignment": self.prefill_alignment,
            "prefill_severe": self.prefill_severe,
            "physical_disqualifications": list(self.physical_disqualifications),
        }


@dataclass(frozen=True)
class CustomsTraceReceipt:
    """完整报关检索追踪单：记录跨模块纪元证明、扩展证据、候选单与人工复核结论。"""

    trace_id: str
    declaration_id: str
    raw_query: str
    normalized_query: str
    created_at: str
    epoch_proof: EpochPropagationProof
    expansion_evidence: ExpansionEvidence
    decision: str
    requires_manual_review: bool
    recommended_hs_code: str | None
    top_candidate_hs_code: str | None
    calibrated_confidence: float
    top2_margin: float
    normalized_entropy: float
    rejection_reasons: tuple[str, ...]
    top_candidates: tuple[dict[str, Any], ...]
    proof_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "declaration_id": self.declaration_id,
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "created_at": self.created_at,
            "epoch_proof": self.epoch_proof.to_dict(),
            "expansion_evidence": self.expansion_evidence.to_dict(),
            "decision": self.decision,
            "requires_manual_review": self.requires_manual_review,
            "recommended_hs_code": self.recommended_hs_code,
            "top_candidate_hs_code": self.top_candidate_hs_code,
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "top2_margin": round(self.top2_margin, 6),
            "normalized_entropy": round(self.normalized_entropy, 6),
            "rejection_reasons": list(self.rejection_reasons),
            "top_candidates": list(self.top_candidates),
            "proof_digest": self.proof_digest,
        }
