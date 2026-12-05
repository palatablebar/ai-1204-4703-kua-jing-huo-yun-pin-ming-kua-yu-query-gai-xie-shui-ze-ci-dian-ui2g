"""M6 公开数据契约：温度缩放拟合报告、校准候选与拒识门控决策单。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AmbiguityGateConfig:
    """概率校准与高歧义/OOD 拒识门控阈值配置。"""

    default_temperature: float = 1.35
    min_temperature: float = 0.25
    max_temperature: float = 5.0
    min_confidence_auto_pass: float = 0.58
    min_top2_margin: float = 0.12
    max_normalized_entropy: float = 0.78
    ood_min_lexical_coverage: float = 0.15
    ood_min_semantic_cosine: float = 0.22

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_temperature": self.default_temperature,
            "min_temperature": self.min_temperature,
            "max_temperature": self.max_temperature,
            "min_confidence_auto_pass": self.min_confidence_auto_pass,
            "min_top2_margin": self.min_top2_margin,
            "max_normalized_entropy": self.max_normalized_entropy,
            "ood_min_lexical_coverage": self.ood_min_lexical_coverage,
            "ood_min_semantic_cosine": self.ood_min_semantic_cosine,
        }


@dataclass(frozen=True)
class CalibrationSample:
    """温度缩放验证样本（未校准 logits 与人工复核真实类别索引）。"""

    sample_id: str
    logits: tuple[float, ...]
    true_index: int


@dataclass(frozen=True)
class TemperatureFitReport:
    """温度缩放拟合前后 NLL 与期望校准误差（ECE）对比报告。"""

    optimal_temperature: float
    sample_count: int
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimal_temperature": round(self.optimal_temperature, 6),
            "sample_count": self.sample_count,
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
        }


@dataclass(frozen=True)
class CalibratedCandidate:
    """经过温度缩放概率校准后的 HS 税目候选条目。"""

    rank: int
    hs_code: str
    title_zh: str
    raw_probability: float
    calibrated_probability: float
    fused_logit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "hs_code": self.hs_code,
            "title_zh": self.title_zh,
            "raw_probability": round(self.raw_probability, 6),
            "calibrated_probability": round(self.calibrated_probability, 6),
            "fused_logit": round(self.fused_logit, 6),
        }


@dataclass(frozen=True)
class GateDecision:
    """校准门控最终结论：自动放行（AUTO_PASS）或显式拒识转人工复核（MANUAL_REVIEW）。"""

    decision: str
    requires_manual_review: bool
    recommended_hs_code: str | None
    top_candidate_hs_code: str | None
    temperature_used: float
    calibrated_confidence: float
    top2_margin: float
    normalized_entropy: float
    ood_flagged: bool
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)
    calibrated_candidates: tuple[CalibratedCandidate, ...] = field(default_factory=tuple)
    prefill_alignment: str = "ABSENT"
    prefill_severe: bool = False
    physical_disqualifications: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "requires_manual_review": self.requires_manual_review,
            "recommended_hs_code": self.recommended_hs_code,
            "top_candidate_hs_code": self.top_candidate_hs_code,
            "temperature_used": round(self.temperature_used, 6),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "top2_margin": round(self.top2_margin, 6),
            "normalized_entropy": round(self.normalized_entropy, 6),
            "ood_flagged": self.ood_flagged,
            "rejection_reasons": list(self.rejection_reasons),
            "calibrated_candidates": [item.to_dict() for item in self.calibrated_candidates],
            "prefill_alignment": self.prefill_alignment,
            "prefill_severe": self.prefill_severe,
            "physical_disqualifications": list(self.physical_disqualifications),
        }
