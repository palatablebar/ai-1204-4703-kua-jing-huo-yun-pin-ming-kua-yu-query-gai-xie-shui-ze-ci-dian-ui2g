"""M4 单元测试：纪元绑定双语扩展词图构建与版本指纹缓存失效（TRAP-54）。"""

from __future__ import annotations

import unittest

from freight_hs_query.bilingual_expand.contracts import ExpansionConfig
from freight_hs_query.bilingual_expand.service import BilingualExpandService
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.tariff_glossary.contracts import SynonymEdge
from freight_hs_query.tariff_glossary.service import TariffGlossaryService
from freight_hs_query.token_offsets.service import TokenOffsetService


class TestBilingualExpand(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.token_service = TokenOffsetService()
        self.glossary_service = TariffGlossaryService(self.vault)
        self.epoch_service = EffectiveEpochService(self.vault)
        self.expand_service = BilingualExpandService(
            vault=self.vault,
            token_service=self.token_service,
            glossary_service=self.glossary_service,
            epoch_service=self.epoch_service,
        )

        r25 = self.epoch_service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        self.glossary_service.ingest_edges(
            "HS-2025-CN",
            [
                SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
                SynonymEdge("li-ion battery", "li-ion batt", "en", "abbrev", 0.92, "8507.60"),
            ],
            replace_existing=True,
        )
        self.epoch_service.activate_epoch("HS-2025-CN", expected_version=r25.epoch.lock_version)

        self.r26 = self.epoch_service.register_epoch(
            "HS-2026-CN", "2026增补", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"
        )
        self.glossary_service.ingest_edges(
            "HS-2026-CN",
            [
                SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
                SynonymEdge("固态锂电池", "solid-state li-ion battery", "zh", "en", 0.97, "8507.61"),
                SynonymEdge("solid-state li-ion battery", "ssb cell", "en", "abbrev", 0.95, "8507.61"),
            ],
            replace_existing=True,
        )

    def tearDown(self) -> None:
        self.vault.close()

    def test_first_miss_then_exact_cache_hit(self) -> None:
        _, first = self.expand_service.expand_query("LI-ION BATT 3.7V")
        _, second = self.expand_service.expand_query("li-ion batt ３.７Ｖ")

        self.assertEqual(first.cache_status, "MISS")
        self.assertEqual(second.cache_status, "HIT")
        self.assertEqual(first.epoch_id, "HS-2025-CN")
        self.assertIn("锂离子蓄电池", second.lexical_terms)
        self.assertIn("8507.60", second.hs_hint_weights)

    def test_trap_54_epoch_switch_invalidates_stale_expansion_cache(self) -> None:
        """TRAP-54: 激活新税则纪元后，旧纪元的查询扩展缓存必须自动作废并按新纪元词典重算。"""
        query = "SSB cell solid-state li-ion battery"
        _, before_2026 = self.expand_service.expand_query(query)
        self.assertEqual(before_2026.epoch_id, "HS-2025-CN")
        self.assertNotIn("8507.61", before_2026.hs_hint_weights)

        # 切换到 2026 税则纪元
        ep26 = self.epoch_service.get_epoch("HS-2026-CN")
        self.epoch_service.activate_epoch("HS-2026-CN", expected_version=ep26.lock_version)

        _, after_2026 = self.expand_service.expand_query(query)
        self.assertEqual(after_2026.epoch_id, "HS-2026-CN")
        self.assertEqual(after_2026.cache_status, "INVALIDATED_EPOCH_CHANGE")
        self.assertEqual(after_2026.invalidated_entries, 1)
        self.assertIn("固态锂电池", after_2026.lexical_terms)
        self.assertIn("8507.61", after_2026.hs_hint_weights)

    def test_trap_54_config_digest_change_invalidates_stale_cache(self) -> None:
        """TRAP-54: 扩展配置参数变更导致 config_digest 改变时，旧缓存自动失效并重算权重。"""
        cfg_a = ExpansionConfig(cross_lingual_decay=0.85, max_synonyms_per_term=8)
        cfg_b = ExpansionConfig(cross_lingual_decay=0.60, max_synonyms_per_term=8)

        _, lat_a = self.expand_service.expand_query("li-ion batt", config=cfg_a)
        _, lat_b = self.expand_service.expand_query("li-ion batt", config=cfg_b)

        self.assertNotEqual(lat_a.config_digest, lat_b.config_digest)
        self.assertEqual(lat_b.cache_status, "INVALIDATED_CONFIG_CHANGE")
        self.assertEqual(lat_b.invalidated_entries, 1)

    def test_trap_54_glossary_revision_change_invalidates_cache(self) -> None:
        """TRAP-54: 同一纪元内修订词典边后，glossary_digest 改变触发自动失效重算。"""
        _, lat_before = self.expand_service.expand_query("li-ion batt")
        self.glossary_service.ingest_edges(
            "HS-2025-CN",
            [SynonymEdge("li-ion batt", "储能锂电芯", "abbrev", "zh", 0.91, "8507.60")],
            replace_existing=False,
        )
        _, lat_after = self.expand_service.expand_query("li-ion batt")
        self.assertEqual(lat_after.cache_status, "INVALIDATED_GLOSSARY_CHANGE")
        self.assertIn("储能锂电芯", lat_after.lexical_terms)
        self.assertNotEqual(lat_before.glossary_digest, lat_after.glossary_digest)

    def test_purge_stale_caches_and_cache_stats(self) -> None:
        self.expand_service.expand_query("li-ion batt")
        stats_before = self.expand_service.cache_stats()
        self.assertEqual(stats_before["total_entries"], 1)

        ep26 = self.epoch_service.get_epoch("HS-2026-CN")
        self.epoch_service.activate_epoch("HS-2026-CN", expected_version=ep26.lock_version)
        purged = self.expand_service.purge_stale_caches()
        self.assertEqual(purged, 1)
        self.assertEqual(self.expand_service.cache_stats()["total_entries"], 0)

    def test_spec_tokens_excluded_from_expansion_and_persisted(self) -> None:
        """规格与预填税号不当作普通检索词展开，但作为结构化事实进入词图。"""
        _, lattice = self.expand_service.expand_query(
            "li-ion batt 3.7V 15kg 8507.60", prefilled_hs_codes=("8507.60",)
        )
        self.assertNotIn("3.7v", lattice.lexical_terms)
        self.assertNotIn("15kg", lattice.lexical_terms)
        self.assertNotIn("8507.60", lattice.lexical_terms)
        kinds = {fact.kind for fact in lattice.spec_facts}
        self.assertEqual(kinds, {"voltage", "weight"})
        self.assertEqual(lattice.prefilled_hs_codes, ("8507.60",))

    def test_prefill_spec_change_invalidates_cache(self) -> None:
        """同一品名附带不同预填规格时必须隔离缓存，避免旧词图/规格污染。"""
        from freight_hs_query.token_offsets.span_tokenizer import spec_fact_from_value

        _, first = self.expand_service.expand_query("li-ion batt 3.7V")
        _, second = self.expand_service.expand_query(
            "li-ion batt 3.7V", prefill_specs=(spec_fact_from_value("weight", 40.0, "kg"),)
        )
        self.assertEqual(first.cache_status, "MISS")
        # 规格变化导致缓存键变化，不能命中旧条目
        self.assertNotEqual(second.cache_status, "HIT")
        self.assertEqual(len(second.spec_facts), 2)


if __name__ == "__main__":
    unittest.main()
