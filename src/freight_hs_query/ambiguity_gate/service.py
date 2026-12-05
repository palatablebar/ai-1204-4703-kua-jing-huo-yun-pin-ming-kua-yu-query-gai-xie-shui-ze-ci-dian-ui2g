"""M6 服务门面：管理温度缩放参数拟合、在线概率校准与显式拒识门控评估。"""

from __future__ import annotations

from typing import Any

from freight_hs_query.ambiguity_gate.calibration_gate import (
    CalibrationGateEngine,
    compute_ece,
    compute_nll,
)
from freight_hs_query.ambiguity_gate.contracts import (
    AmbiguityGateConfig,
    CalibrationSample,
    GateDecision,
    TemperatureFitReport,
)
from freight_hs_query.heading_ranker.contracts import RankingResult


class AmbiguityGateService:
    """税目候选温度缩放概率校准与高歧义/OOD 显式拒识服务。"""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("ambiguity_gate", {})
        self.config = AmbiguityGateConfig(
            default_temperature=float(cfg.get("default_temperature", 1.35)),
            min_temperature=float(cfg.get("min_temperature", 0.25)),
            max_temperature=float(cfg.get("max_temperature", 5.0)),
            min_confidence_auto_pass=float(cfg.get("min_confidence_auto_pass", 0.58)),
            min_top2_margin=float(cfg.get("min_top2_margin", 0.12)),
            max_normalized_entropy=float(cfg.get("max_normalized_entropy", 0.78)),
            ood_min_lexical_coverage=float(cfg.get("ood_min_lexical_coverage", 0.15)),
            ood_min_semantic_cosine=float(cfg.get("ood_min_semantic_cosine", 0.22)),
        )
        self._engine = CalibrationGateEngine(self.config)
        self._active_temperature = self.config.default_temperature

    @property
    def active_temperature(self) -> float:
        """返回当前生效的温度缩放系数。"""
        return self._active_temperature

    def fit_and_apply_temperature(
        self,
        raw_samples: list[dict[str, Any]] | list[CalibrationSample],
    ) -> TemperatureFitReport:
        """利用验证集拟合最优温度系数并更新在线门控温度。"""
        samples: list[CalibrationSample] = []
        for idx, item in enumerate(raw_samples):
            if isinstance(item, CalibrationSample):
                samples.append(item)
            else:
                samples.append(
                    CalibrationSample(
                        sample_id=str(item.get("sample_id", f"S-{idx}")),
                        logits=tuple(float(v) for v in item["logits"]),
                        true_index=int(item["true_index"]),
                    )
                )
        report = self._engine.fit_temperature(samples)
        self._active_temperature = report.optimal_temperature
        return report

    def evaluate_ranking(
        self,
        ranking: RankingResult,
        temperature: float | None = None,
    ) -> GateDecision:
        """执行温度缩放概率校准与高歧义/OOD 显式拒识门控决策。"""
        used_temp = self._active_temperature if temperature is None else float(temperature)
        return self._engine.evaluate(ranking=ranking, temperature=used_temp)

    def measure_calibration_metrics(
        self,
        samples: list[CalibrationSample],
        temperature: float,
    ) -> dict[str, float]:
        """在指定温度下评估验证集 NLL 与 ECE 指标。"""
        return {
            "temperature": round(float(temperature), 6),
            "nll": round(compute_nll(samples, temperature), 6),
            "ece": round(compute_ece(samples, temperature), 6),
        }
