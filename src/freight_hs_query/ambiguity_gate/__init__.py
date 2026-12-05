"""M6: 税目候选温度缩放概率校准与高歧义/分布外新品名显式拒识门控模块。"""

from __future__ import annotations

from freight_hs_query.ambiguity_gate.contracts import (
    AmbiguityGateConfig,
    CalibratedCandidate,
    CalibrationSample,
    GateDecision,
    TemperatureFitReport,
)
from freight_hs_query.ambiguity_gate.service import AmbiguityGateService

__all__ = [
    "AmbiguityGateConfig",
    "AmbiguityGateService",
    "CalibratedCandidate",
    "CalibrationSample",
    "GateDecision",
    "TemperatureFitReport",
]
