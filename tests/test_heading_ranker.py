"""M5 单元测试：异构 BM25/语义分数分位数+RRF 融合与数值稳定 Softmax/LogSumExp（TRAP-31 / TRAP-50）。"""

from __future__ import annotations

import math
import unittest

from freight_hs_query.bilingual_expand.service import BilingualExpandService
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.heading_ranker.service import HeadingRankerService
from freight_hs_query.tariff_glossary.contracts import SynonymEdge
from freight_hs_query.tariff_glossary.service import TariffGlossaryService
from freight_hs_query.token_offsets.service import TokenOffsetService


def _naive_linear_fusion(
    lexical: dict[str, float], semantic: dict[str, float], w_lex: float = 0.5, w_sem: float = 0.5
) -> list[str]:
    """反例对照：朴素线性加权会在单通道尺度放大时发生排序翻转。"""
    return sorted(
        lexical.keys(),
        key=lambda k: -(w_lex * lexical[k] + w_sem * semantic[k]),
    )


class TestHeadingRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.token_service = TokenOffsetService()
        self.glossary_service = TariffGlossaryService(self.vault)
        self.epoch_service = EffectiveEpochService(self.vault)
        self.expand_service = BilingualExpandService(
            self.vault, self.token_service, self.glossary_service, self.epoch_service
        )
        self.ranker = HeadingRankerService(self.vault)

        reg = self.epoch_service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        self.glossary_service.ingest_edges(
            "HS-2025-CN",
            [
                SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
                SynonymEdge("不锈钢螺钉", "ss304 bolt", "zh", "abbrev", 0.94, "7318.15"),
            ],
            replace_existing=True,
        )
        self.vault.upsert_headings(
            "HS-2025-CN",
            [
                {
                    "hs_code": "8507.60",
                    "title_zh": "锂离子蓄电池",
                    "title_en": "Lithium-ion electric accumulators",
                    "duty_rate": 0.08,
                    "keywords": ["锂离子蓄电池", "li-ion", "battery", "3.7v"],
                    "vector": [0.98, 0.02, 0.05],
                },
                {
                    "hs_code": "7318.15",
                    "title_zh": "不锈钢螺钉及螺栓",
                    "title_en": "Stainless steel threaded screws and bolts",
                    "duty_rate": 0.06,
                    "keywords": ["不锈钢螺钉", "ss304", "bolt", "screw"],
                    "vector": [0.02, 0.99, 0.03],
                },
                {
                    "hs_code": "8504.40",
                    "title_zh": "静止式变流器",
                    "title_en": "Static power converters",
                    "duty_rate": 0.05,
                    "keywords": ["逆变器", "converter", "power"],
                    "vector": [0.25, 0.02, 0.96],
                },
            ],
        )
        self.epoch_service.activate_epoch("HS-2025-CN", expected_version=reg.epoch.lock_version)

    def tearDown(self) -> None:
        self.vault.close()

    def test_trap_50_scale_invariance_under_bm25_constant_multiplier(self) -> None:
        """TRAP-50: 将 BM25 词法通道整体乘以任意正常数（如 ×100 或 ×0.001），RRF/分位数融合排序与分数严格不变。"""
        bm25 = {"8507.60": 1.20, "8504.40": 1.35, "7318.15": 0.90, "8541.43": 0.40}
        cosine = {"8507.60": 0.95, "8504.40": 0.25, "7318.15": 0.62, "8541.43": 0.10}

        base_fused = self.ranker.fuse_channels(bm25, cosine)
        scaled_up = self.ranker.fuse_channels({k: v * 100.0 for k, v in bm25.items()}, cosine)
        scaled_down = self.ranker.fuse_channels({k: v * 0.001 for k, v in bm25.items()}, cosine)

        self.assertEqual([k for k, _ in base_fused], [k for k, _ in scaled_up])
        self.assertEqual([k for k, _ in base_fused], [k for k, _ in scaled_down])
        for (_, s_base), (_, s_up) in zip(base_fused, scaled_up):
            self.assertAlmostEqual(s_base, s_up, places=10)

        # 反例对照：朴素线性加权在 BM25 × 100 时 Top1 从 8507.60 崩溃翻转为 8504.40
        naive_base = _naive_linear_fusion(bm25, cosine)
        naive_scaled = _naive_linear_fusion({k: v * 100.0 for k, v in bm25.items()}, cosine)
        self.assertEqual(naive_base[0], "8507.60")
        self.assertEqual(naive_scaled[0], "8504.40")
        self.assertNotEqual(naive_base[0], naive_scaled[0])

    def test_trap_31_extreme_positive_and_negative_logits_softmax_stability(self) -> None:
        """TRAP-31: 极端大正/大负 logits 下 LogSumExp 与 Softmax 绝不溢出或产生 NaN/Inf，概率和严格为 1。"""
        huge_pos = [1e6, 1e6 - 1.0, 1e6 - 5.0, -1e6]
        probs_pos, lse_pos = self.ranker.normalize_logits(huge_pos, temperature=1.0)
        self.assertTrue(math.isfinite(lse_pos))
        self.assertAlmostEqual(sum(probs_pos), 1.0, places=12)
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs_pos))
        self.assertGreater(probs_pos[0], probs_pos[1])

        huge_neg = [-1e6, -1e6 - 2.0, -1e6 - 10.0]
        probs_neg, lse_neg = self.ranker.normalize_logits(huge_neg, temperature=1.0)
        self.assertTrue(math.isfinite(lse_neg))
        self.assertAlmostEqual(sum(probs_neg), 1.0, places=12)
        self.assertGreater(probs_neg[0], probs_neg[1])

    def test_trap_31_shift_invariance_and_invalid_logit_rejection(self) -> None:
        """TRAP-31: Logits 整体平移常数后 Softmax 概率分布完全不变，非有限值显式报错。"""
        base_probs, _ = self.ranker.normalize_logits([2.4, 1.1, -0.3])
        shifted_probs, _ = self.ranker.normalize_logits([2.4 + 5000.0, 1.1 + 5000.0, -0.3 + 5000.0])
        for a, b in zip(base_probs, shifted_probs):
            self.assertAlmostEqual(a, b, places=12)

        with self.assertRaises(ValueError):
            self.ranker.normalize_logits([1.0, float("nan"), 0.5])
        with self.assertRaises(ValueError):
            self.ranker.normalize_logits([1.0, 0.5], temperature=0.0)

    def test_rank_for_lattice_retrieves_expected_hs_heading(self) -> None:
        _, lattice = self.expand_service.expand_query("SS304 bolt 不锈钢紧固件")
        ranking = self.ranker.rank_for_lattice(lattice)

        self.assertEqual(ranking.epoch_id, "HS-2025-CN")
        self.assertEqual(ranking.candidates[0].hs_code, "7318.15")
        self.assertGreater(ranking.candidates[0].bm25_score, 0.0)
        self.assertGreater(ranking.candidates[0].semantic_cosine, 0.8)
        self.assertGreater(ranking.lexical_coverage, 0.3)

    def test_ood_query_yields_zero_lexical_and_zero_semantic_signal(self) -> None:
        _, lattice = self.expand_service.expand_query("量子拓扑超导悬浮谐振腔 cryogenic metamaterial")
        ranking = self.ranker.rank_for_lattice(lattice)

        self.assertEqual(ranking.max_bm25_score, 0.0)
        self.assertEqual(ranking.max_semantic_cosine, 0.0)
        self.assertEqual(ranking.lexical_coverage, 0.0)
        self.assertAlmostEqual(sum(c.raw_probability for c in ranking.candidates), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
