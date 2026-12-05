"""M2 单元测试：多语种同义等价类归并顺序无关性与 SQLite 词典持久化（TRAP-22）。"""

from __future__ import annotations

import random
import unittest

from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.tariff_glossary.contracts import SynonymEdge
from freight_hs_query.tariff_glossary.service import TariffGlossaryService


def _naive_first_seen_canonical(edges: list[SynonymEdge]) -> dict[str, str]:
    """反例对照：按先到先得选取代表元的朴素实现，会在打乱边顺序后产出不同代表元。"""
    rep: dict[str, str] = {}
    for edge in edges:
        a = edge.term_a.strip().casefold()
        b = edge.term_b.strip().casefold()
        if a not in rep and b not in rep:
            rep[a] = a
            rep[b] = a
        elif a in rep and b not in rep:
            rep[b] = rep[a]
        elif b in rep and a not in rep:
            rep[a] = rep[b]
    return rep


class TestTariffGlossary(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.epoch_service = EffectiveEpochService(self.vault)
        self.glossary_service = TariffGlossaryService(self.vault)
        self.epoch_service.register_epoch(
            epoch_id="HS-2025-CN",
            label="2025基线",
            effective_from="2025-01-01T00:00:00Z",
            effective_until="2026-01-01T00:00:00Z",
        )

    def tearDown(self) -> None:
        self.vault.close()

    def _battery_edges(self) -> list[SynonymEdge]:
        return [
            SynonymEdge("锂离子蓄电池", "锂电池", "zh", "zh", 0.96, "8507.60"),
            SynonymEdge("锂电池", "lithium-ion accumulator", "zh", "en", 0.94, "8507.60"),
            SynonymEdge("lithium-ion accumulator", "li-ion battery", "en", "en", 0.98, "8507.60"),
            SynonymEdge("li-ion battery", "LI-ION BATT", "en", "abbrev", 0.92, "8507.60"),
            SynonymEdge("不锈钢螺钉", "stainless steel screw", "zh", "en", 0.95, "7318.15"),
            SynonymEdge("stainless steel screw", "SS304 bolt", "en", "abbrev", 0.91, "7318.15"),
        ]

    def test_trap_22_permutation_invariant_canonical_representative(self) -> None:
        """TRAP-22: 任意打乱多语同义边输入顺序，归并后的等价类 ID、代表元与词典摘要必须完全一致。"""
        base_edges = self._battery_edges()
        base_clusters, base_digest = self.glossary_service.merge_edges_preview(base_edges)

        rng = random.Random(20261204)
        for _ in range(12):
            shuffled = list(base_edges)
            rng.shuffle(shuffled)
            flipped = [
                SynonymEdge(e.term_b, e.term_a, e.lang_b, e.lang_a, e.weight, e.hs_hint)
                if rng.random() > 0.5
                else e
                for e in shuffled
            ]
            clusters, digest = self.glossary_service.merge_edges_preview(flipped)
            self.assertEqual(digest, base_digest)
            self.assertEqual([c.synset_id for c in clusters], [c.synset_id for c in base_clusters])
            self.assertEqual([c.canonical_term for c in clusters], [c.canonical_term for c in base_clusters])

        # 反例：朴素先到先得策略在反转顺序后代表元改变
        naive_forward = _naive_first_seen_canonical(base_edges[:4])
        naive_reverse = _naive_first_seen_canonical(list(reversed(base_edges[:4])))
        self.assertNotEqual(naive_forward["li-ion batt"], naive_reverse["li-ion batt"])

    def test_transitive_closure_across_three_languages(self) -> None:
        snap = self.glossary_service.ingest_edges("HS-2025-CN", self._battery_edges(), replace_existing=True)
        self.assertEqual(len(snap.clusters), 2)

        by_abbrev = self.glossary_service.lookup_term_cluster("HS-2025-CN", "li-ion batt")
        by_zh = self.glossary_service.lookup_term_cluster("HS-2025-CN", "锂离子蓄电池")
        self.assertIsNotNone(by_abbrev)
        self.assertIsNotNone(by_zh)
        assert by_abbrev is not None and by_zh is not None
        self.assertEqual(by_abbrev.synset_id, by_zh.synset_id)
        self.assertEqual(by_abbrev.canonical_term, by_zh.canonical_term)
        self.assertIn("8507.60", by_abbrev.hs_hints)

    def test_fullwidth_and_case_folding_lookup(self) -> None:
        self.glossary_service.ingest_edges("HS-2025-CN", self._battery_edges(), replace_existing=True)
        cluster = self.glossary_service.lookup_term_cluster("HS-2025-CN", "  ＳＳ３０４   BOLT ")
        self.assertIsNotNone(cluster)
        assert cluster is not None
        self.assertIn("不锈钢螺钉", cluster.member_terms())

    def test_ingest_updates_epoch_glossary_revision_and_digest(self) -> None:
        snap1 = self.glossary_service.ingest_edges("HS-2025-CN", self._battery_edges()[:4], replace_existing=True)
        ep1 = self.epoch_service.get_epoch("HS-2025-CN")
        self.assertEqual(ep1.glossary_revision, snap1.glossary_revision)
        self.assertEqual(ep1.glossary_digest, snap1.glossary_digest)

        snap2 = self.glossary_service.ingest_edges("HS-2025-CN", self._battery_edges()[4:], replace_existing=False)
        ep2 = self.epoch_service.get_epoch("HS-2025-CN")
        self.assertGreater(ep2.glossary_revision, ep1.glossary_revision)
        self.assertNotEqual(ep2.glossary_digest, ep1.glossary_digest)
        self.assertEqual(len(snap2.clusters), 2)

    def test_match_query_clusters_supports_phrases_and_cjk_substrings(self) -> None:
        self.glossary_service.ingest_edges("HS-2025-CN", self._battery_edges(), replace_existing=True)
        matches = self.glossary_service.match_query_clusters(
            "HS-2025-CN",
            ("工业级不锈钢螺钉", "ss304", "bolt"),
        )
        matched_ids = {cluster.synset_id for _, cluster in matches}
        self.assertEqual(len(matched_ids), 1)
        matched_triggers = {trigger for trigger, _ in matches}
        self.assertIn("不锈钢螺钉", matched_triggers)
        self.assertIn("ss304 bolt", matched_triggers)


if __name__ == "__main__":
    unittest.main()
