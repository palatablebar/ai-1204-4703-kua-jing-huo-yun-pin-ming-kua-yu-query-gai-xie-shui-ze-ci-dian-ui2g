"""温度缩放概率校准拟合与 OOD/高歧义显式拒识门控引擎（TRAP-44）。"""

from __future__ import annotations

import math

from freight_hs_query.ambiguity_gate.contracts import (
    AmbiguityGateConfig,
    CalibratedCandidate,
    CalibrationSample,
    GateDecision,
    TemperatureFitReport,
)
from freight_hs_query.heading_ranker.contracts import RankingResult


def _local_softmax(logits: tuple[float, ...] | list[float], temperature: float) -> list[float]:
    if not logits:
        return []
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return [1.0 / len(scaled)] * len(scaled)
    return [e / denom for e in exps]


def compute_nll(samples: list[CalibrationSample], temperature: float) -> float:
    """计算给定温度缩放参数下验证集的平均负对数似然（NLL）。"""
    if not samples:
        return 0.0
    total = 0.0
    for sample in samples:
        probs = _local_softmax(sample.logits, temperature)
        p_true = max(1e-15, probs[sample.true_index])
        total -= math.log(p_true)
    return total / len(samples)


def compute_ece(
    samples: list[CalibrationSample],
    temperature: float,
    num_bins: int = 10,
) -> float:
    """计算期望校准误差（Expected Calibration Error, ECE）。"""
    if not samples:
        return 0.0
    bin_confs: list[list[float]] = [[] for _ in range(num_bins)]
    bin_accs: list[list[float]] = [[] for _ in range(num_bins)]

    for sample in samples:
        probs = _local_softmax(sample.logits, temperature)
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred_idx]
        acc = 1.0 if pred_idx == sample.true_index else 0.0
        bin_idx = min(num_bins - 1, int(conf * num_bins))
        bin_confs[bin_idx].append(conf)
        bin_accs[bin_idx].append(acc)

    ece = 0.0
    n = len(samples)
    for confs, accs in zip(bin_confs, bin_accs):
        if not confs:
            continue
        avg_conf = sum(confs) / len(confs)
        avg_acc = sum(accs) / len(accs)
        ece += (len(confs) / n) * abs(avg_conf - avg_acc)
    return ece


def normalized_shannon_entropy(probs: list[float]) -> float:
    """计算归一化香农熵 H(p) / ln(K)，范围 [0, 1]。"""
    if len(probs) <= 1:
        return 0.0
    ent = 0.0
    for p in probs:
        if p > 1e-15:
            ent -= p * math.log(p)
    max_ent = math.log(len(probs))
    return max(0.0, min(1.0, ent / max_ent))


class CalibrationGateEngine:
    """拟合最优温度缩放因子并依据置信度、Top1-Top2 间隔、熵与 OOD 指标执行显式拒识。"""

    def __init__(self, config: AmbiguityGateConfig | None = None) -> None:
        self.config = config or AmbiguityGateConfig()

    def fit_temperature(self, samples: list[CalibrationSample]) -> TemperatureFitReport:
        """基于验证样本的网格扫描 + 黄金分割搜索最小化 NLL 拟合最优温度 T（TRAP-44）。"""
        if not samples:
            return TemperatureFitReport(
                optimal_temperature=self.config.default_temperature,
                sample_count=0,
                nll_before=0.0,
                nll_after=0.0,
                ece_before=0.0,
                ece_after=0.0,
            )

        low = float(self.config.min_temperature)
        high = float(self.config.max_temperature)
        steps = 48
        grid = [low + (high - low) * i / steps for i in range(steps + 1)]
        best_idx = min(range(len(grid)), key=lambda idx: compute_nll(samples, grid[idx]))
        left = grid[max(0, best_idx - 1)]
        right = grid[min(len(grid) - 1, best_idx + 1)]

        # 黄金分割局部精确收敛
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = right - phi * (right - left)
        d = left + phi * (right - left)
        fc = compute_nll(samples, c)
        fd = compute_nll(samples, d)
        for _ in range(32):
            if fc < fd:
                right = d
                d = c
                fd = fc
                c = right - phi * (right - left)
                fc = compute_nll(samples, c)
            else:
                left = c
                c = d
                fc = fd
                d = left + phi * (right - left)
                fd = compute_nll(samples, d)

        t_opt = (left + right) / 2.0
        return TemperatureFitReport(
            optimal_temperature=t_opt,
            sample_count=len(samples),
            nll_before=compute_nll(samples, 1.0),
            nll_after=compute_nll(samples, t_opt),
            ece_before=compute_ece(samples, 1.0),
            ece_after=compute_ece(samples, t_opt),
        )

    def evaluate(
        self,
        ranking: RankingResult,
        temperature: float | None = None,
    ) -> GateDecision:
        """对税目候选执行温度缩放校准，并对高歧义或分布外未知品名显式拒识转人工复核（TRAP-44）。"""
        temp = float(temperature if temperature is not None else self.config.default_temperature)
        if temp <= 0.0 or not math.isfinite(temp):
            raise ValueError(f"Invalid calibration temperature: {temp}")

        if not ranking.candidates or not ranking.all_logits:
            return GateDecision(
                decision="MANUAL_REVIEW",
                requires_manual_review=True,
                recommended_hs_code=None,
                top_candidate_hs_code=None,
                temperature_used=temp,
                calibrated_confidence=0.0,
                top2_margin=0.0,
                normalized_entropy=1.0,
                ood_flagged=True,
                rejection_reasons=("DEGRADED_NO_CANDIDATES",),
                calibrated_candidates=(),
                prefill_alignment=ranking.prefill_alignment,
                prefill_severe=ranking.prefill_severe,
                physical_disqualifications=ranking.physical_disqualifications,
            )

        calibrated_all = _local_softmax(ranking.all_logits, temp)
        calibrated_items: list[CalibratedCandidate] = []
        for idx, cand in enumerate(ranking.candidates):
            cal_p = calibrated_all[idx] if idx < len(calibrated_all) else 0.0
            calibrated_items.append(
                CalibratedCandidate(
                    rank=cand.rank,
                    hs_code=cand.hs_code,
                    title_zh=cand.title_zh,
                    raw_probability=cand.raw_probability,
                    calibrated_probability=cal_p,
                    fused_logit=cand.fused_logit,
                )
            )

        top1_prob = calibrated_items[0].calibrated_probability
        top2_prob = calibrated_items[1].calibrated_probability if len(calibrated_items) > 1 else 0.0
        margin = max(0.0, top1_prob - top2_prob)
        norm_entropy = normalized_shannon_entropy(calibrated_all)

        reasons: list[str] = []
        ood_flagged = False

        if (
            ranking.lexical_coverage < self.config.ood_min_lexical_coverage
            and ranking.max_semantic_cosine < self.config.ood_min_semantic_cosine
        ):
            ood_flagged = True
            reasons.append("OOD_LOW_LEXICAL_SEMANTIC")
        elif ranking.max_bm25_score <= 1e-9 and ranking.lexical_coverage <= 0.0:
            ood_flagged = True
            reasons.append("OOD_UNKNOWN_COMMODITY")

        if margin < self.config.min_top2_margin:
            reasons.append("NARROW_TOP2_MARGIN")
        if norm_entropy > self.config.max_normalized_entropy:
            reasons.append("HIGH_ENTROPY_AMBIGUITY")
        if top1_prob < self.config.min_confidence_auto_pass:
            reasons.append("LOW_CALIBRATED_CONFIDENCE")

        # 预填税号与品名主判严重背离时不可自动放行（即便置信度达标也强制转人工复核）
        if ranking.prefill_severe:
            reasons.append("PREFILL_NAME_SEVERE_DISAGREE")
        # Top1 候选物理越限则失去高置信放行资格
        top_cand = ranking.candidates[0]
        if not top_cand.eligible_for_high_confidence or top_cand.physical_violations:
            reasons.append("TOP_CANDIDATE_PHYSICAL_EXCEEDED")

        top_hs = calibrated_items[0].hs_code
        common = dict(
            temperature_used=temp,
            calibrated_confidence=top1_prob,
            top2_margin=margin,
            normalized_entropy=norm_entropy,
            ood_flagged=ood_flagged,
            calibrated_candidates=tuple(calibrated_items),
            prefill_alignment=ranking.prefill_alignment,
            prefill_severe=ranking.prefill_severe,
            physical_disqualifications=ranking.physical_disqualifications,
        )
        if reasons:
            return GateDecision(
                decision="MANUAL_REVIEW",
                requires_manual_review=True,
                recommended_hs_code=None,
                top_candidate_hs_code=top_hs,
                rejection_reasons=tuple(reasons),
                **common,
            )

        return GateDecision(
            decision="AUTO_PASS",
            requires_manual_review=False,
            recommended_hs_code=top_hs,
            top_candidate_hs_code=top_hs,
            rejection_reasons=(),
            **common,
        )
