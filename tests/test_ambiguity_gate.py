"""M6 单元测试：税目候选温度缩放概率校准与高歧义/OOD 显式拒识门控（TRAP-44）。"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from freight_hs_query.ambiguity_gate.service import AmbiguityGateService
from freight_hs_query.heading_ranker.contracts import HeadingCandidate, RankingResult


def _make_ranking(
    logits: tuple[float, ...],
    lexical_coverage: float,
    max_bm25: float,
    max_cosine: float,
) -> RankingResult:
    candidates = tuple(
        HeadingCandidate(
            rank=idx + 1,
            hs_code=f"850{idx}.00",
            title_zh=f"测试税目{idx}",
            title_en=f"Heading {idx}",
            duty_rate=0.05,
            bm25_score=max_bm25 if idx == 0 else max_bm25 * 0.4,
            semantic_cosine=max_cosine if idx == 0 else max_cosine * 0.5,
            lexical_rank=float(idx + 1),
            semantic_rank=float(idx + 1),
            lexical_quantile=max(0.0, 1.0 - idx * 0.25),
            semantic_quantile=max(0.0, 1.0 - idx * 0.25),
            fused_score=val / 6.0,
            fused_logit=val,
            raw_probability=0.0,
        )
        for idx, val in enumerate(logits)
    )
    return RankingResult(
        epoch_id="HS-2025-CN",
        total_headings_evaluated=len(logits),
        lexical_coverage=lexical_coverage,
        max_bm25_score=max_bm25,
        max_semantic_cosine=max_cosine,
        logsumexp_value=max(logits) if logits else float("-inf"),
        candidates=candidates,
        all_logits=logits,
    )


class TestAmbiguityGate(unittest.TestCase):
    def setUp(self) -> None:
        self.service = AmbiguityGateService()
        self.sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "calibration_benchmark.json"

    def test_trap_44_temperature_scaling_reduces_nll_and_ece(self) -> None:
        """TRAP-44: 拟合温度缩放系数 T 后，过自信未校准 logits 的 NLL 与 ECE 必须显著下降。"""
        data = json.loads(self.sample_path.read_text(encoding="utf-8"))
        report = self.service.fit_and_apply_temperature(data["validation_samples"])

        self.assertGreater(report.optimal_temperature, 1.0)
        self.assertLess(report.nll_after, report.nll_before)
        self.assertLess(report.ece_after, report.ece_before)
        self.assertAlmostEqual(self.service.active_temperature, report.optimal_temperature, places=6)

    def test_trap_44_ood_unknown_commodity_explicitly_rejected(self) -> None:
        """TRAP-44: 分布外未知新品名（词法覆盖率与语义余弦均低于阈值）必须显式拒识转人工复核。"""
        ood_ranking = _make_ranking(
            logits=(0.0, 0.0, 0.0, 0.0, 0.0),
            lexical_coverage=0.0,
            max_bm25=0.0,
            max_cosine=0.0,
        )
        decision = self.service.evaluate_ranking(ood_ranking)

        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertTrue(decision.requires_manual_review)
        self.assertIsNone(decision.recommended_hs_code)
        self.assertTrue(decision.ood_flagged)
        self.assertIn("OOD_LOW_LEXICAL_SEMANTIC", decision.rejection_reasons)

    def test_trap_44_high_ambiguity_narrow_margin_rejected(self) -> None:
        """TRAP-44: Top1 与 Top2 候选得分接近且熵过高时，必须拒识并给出 NARROW_TOP2_MARGIN 原因码。"""
        ambiguous = _make_ranking(
            logits=(4.6, 4.45, 4.1, 1.0, 0.5),
            lexical_coverage=0.65,
            max_bm25=3.2,
            max_cosine=0.78,
        )
        decision = self.service.evaluate_ranking(ambiguous, temperature=1.4)

        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertTrue(decision.requires_manual_review)
        self.assertIsNone(decision.recommended_hs_code)
        self.assertIn("NARROW_TOP2_MARGIN", decision.rejection_reasons)
        self.assertLess(decision.top2_margin, 0.12)

    def test_high_confidence_clear_winner_auto_passes(self) -> None:
        clear = _make_ranking(
            logits=(6.2, 1.5, 1.0, 0.4, 0.1),
            lexical_coverage=0.85,
            max_bm25=4.8,
            max_cosine=0.96,
        )
        decision = self.service.evaluate_ranking(clear, temperature=1.35)

        self.assertEqual(decision.decision, "AUTO_PASS")
        self.assertFalse(decision.requires_manual_review)
        self.assertEqual(decision.recommended_hs_code, "8500.00")
        self.assertFalse(decision.ood_flagged)
        self.assertEqual(decision.rejection_reasons, ())
        self.assertGreaterEqual(decision.calibrated_confidence, 0.58)

    def test_empty_ranking_degrades_to_manual_review(self) -> None:
        empty = RankingResult(
            epoch_id="HS-2025-CN",
            total_headings_evaluated=0,
            lexical_coverage=0.0,
            max_bm25_score=0.0,
            max_semantic_cosine=0.0,
            logsumexp_value=float("-inf"),
            candidates=(),
            all_logits=(),
        )
        decision = self.service.evaluate_ranking(empty)
        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertTrue(decision.ood_flagged)
        self.assertIn("DEGRADED_NO_CANDIDATES", decision.rejection_reasons)

    def test_invalid_temperature_rejected(self) -> None:
        ranking = _make_ranking((3.0, 1.0), 0.5, 2.0, 0.8)
        with self.assertRaises(ValueError):
            self.service.evaluate_ranking(ranking, temperature=-0.5)

    def _with_controls(
        self,
        base: RankingResult,
        *,
        prefill_severe: bool,
        top_physical_violation: bool,
    ) -> RankingResult:
        cands = list(base.candidates)
        if top_physical_violation and cands:
            cands[0] = HeadingCandidate(
                **{
                    **{f: getattr(cands[0], f) for f in cands[0].__dataclass_fields__},
                    "physical_violations": ("WEIGHT_EXCEEDS_HEADING_LIMIT",),
                    "eligible_for_high_confidence": False,
                }
            )
        return RankingResult(
            epoch_id=base.epoch_id,
            total_headings_evaluated=base.total_headings_evaluated,
            lexical_coverage=base.lexical_coverage,
            max_bm25_score=base.max_bm25_score,
            max_semantic_cosine=base.max_semantic_cosine,
            logsumexp_value=base.logsumexp_value,
            candidates=tuple(cands),
            all_logits=base.all_logits,
            prefill_alignment="SEVERE_DISAGREE" if prefill_severe else "ABSENT",
            prefill_severe=prefill_severe,
            physical_disqualifications=(
                ("TOP:WEIGHT_EXCEEDS_HEADING_LIMIT",) if top_physical_violation else ()
            ),
            spec_facts=(),
        )

    def test_prefill_severe_disagreement_blocks_auto_pass(self) -> None:
        """预填税号与品名主判严重背离时，即便置信度极高也不可自动放行。"""
        clear = _make_ranking((6.2, 1.5, 1.0, 0.4, 0.1), 0.85, 4.8, 0.96)
        blocked = self._with_controls(clear, prefill_severe=True, top_physical_violation=False)
        decision = self.service.evaluate_ranking(blocked, temperature=1.35)

        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertIsNone(decision.recommended_hs_code)
        self.assertIn("PREFILL_NAME_SEVERE_DISAGREE", decision.rejection_reasons)
        self.assertTrue(decision.prefill_severe)
        self.assertEqual(decision.prefill_alignment, "SEVERE_DISAGREE")

    def test_top_candidate_physical_exceeded_blocks_high_confidence(self) -> None:
        """Top1 候选物理越限（失去高置信资格）时必须转人工复核。"""
        clear = _make_ranking((6.2, 1.5, 1.0, 0.4, 0.1), 0.85, 4.8, 0.96)
        blocked = self._with_controls(clear, prefill_severe=False, top_physical_violation=True)
        decision = self.service.evaluate_ranking(blocked, temperature=1.35)

        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertIsNone(decision.recommended_hs_code)
        self.assertIn("TOP_CANDIDATE_PHYSICAL_EXCEEDED", decision.rejection_reasons)
        self.assertTrue(decision.physical_disqualifications)


if __name__ == "__main__":
    unittest.main()
