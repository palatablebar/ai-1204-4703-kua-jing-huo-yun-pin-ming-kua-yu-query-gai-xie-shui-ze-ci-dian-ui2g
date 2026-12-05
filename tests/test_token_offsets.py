"""M1 单元测试：中英混排、全角规格单位与 Unicode 组合字符精确 Offset 映射（TRAP-45）。"""

from __future__ import annotations

import unicodedata
import unittest

from freight_hs_query.token_offsets.service import TokenOffsetService


class TestTokenOffsets(unittest.TestCase):
    def setUp(self) -> None:
        self.service = TokenOffsetService()

    def test_trap_45_combining_marks_and_fullwidth_exact_roundtrip(self) -> None:
        """TRAP-45: 组合字符 + 全角单位 + 零宽字符混排切分后，char_start/char_end 必须精确回切原文。"""
        raw = "Cafe\u0301滤杯配套 ３０４不锈钢螺丝\u200b M6*20mm ５００ｍＬ"
        result = self.service.tokenize(raw)

        self.assertTrue(result.offsets_verified)
        self.assertGreaterEqual(result.combining_clusters_preserved, 1)
        self.assertGreaterEqual(result.fullwidth_tokens_normalized, 2)
        for span in result.spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.surface)

        norms = result.normalized_terms
        self.assertIn("café", norms)
        self.assertIn("304", norms)
        self.assertIn("不锈钢螺丝", norms)
        self.assertIn("m6*20mm", norms)
        self.assertIn("500ml", norms)

        # 反例对照：若先 NFKC 规范化再按规范化索引切回原文，组合字符长度缩短会导致偏移错位
        folded = unicodedata.normalize("NFKC", raw).replace("\u200b", "")
        naive_idx = folded.find("M6*20mm")
        self.assertNotEqual(raw[naive_idx : naive_idx + len("M6*20mm")], "M6*20mm")

    def test_mixed_bilingual_abbreviations_and_specs(self) -> None:
        raw = "Li-ion电池 3.7V/２０００ｍＡｈ 10G SFP+ module"
        result = self.service.tokenize(raw)

        self.assertTrue(result.offsets_verified)
        by_norm = {span.normalized: span for span in result.spans}
        self.assertEqual(by_norm["li-ion"].kind, "abbrev")
        self.assertEqual(by_norm["电池"].kind, "cjk")
        self.assertEqual(by_norm["3.7v"].kind, "spec_unit")
        self.assertEqual(by_norm["2000mah"].kind, "spec_unit")
        self.assertEqual(by_norm["sfp+"].kind, "abbrev")
        self.assertEqual(raw[by_norm["2000mah"].char_start : by_norm["2000mah"].char_end], "２０００ｍＡｈ")

    def test_hs_code_fragment_classification(self) -> None:
        raw = "报关HS 8507.60 锂离子蓄电池 8542.31.00"
        result = self.service.tokenize(raw)

        self.assertTrue(result.offsets_verified)
        hs_tokens = [span for span in result.spans if span.kind == "hs_code"]
        self.assertEqual([s.normalized for s in hs_tokens], ["8507.60", "8542.31.00"])

    def test_empty_and_zero_width_only_input_degrades_gracefully(self) -> None:
        raw = "  \u200b\ufeff\t\r\n  "
        result = self.service.tokenize(raw)

        self.assertEqual(len(result.spans), 0)
        self.assertTrue(result.offsets_verified)
        self.assertIn("empty_or_non_lexical_query", result.warnings)

    def test_verify_spans_and_extract_term_slices(self) -> None:
        raw = "３０４不锈钢螺钉 SS304 bolt Ｍ６*20mm"
        result = self.service.tokenize(raw)
        audit = self.service.verify_spans(raw, result.spans)
        self.assertTrue(audit["all_exact"])
        self.assertEqual(audit["total_spans"], len(result.spans))

        highlights = self.service.extract_term_slices(raw, {"ss304", "m6*20mm"})
        self.assertEqual(len(highlights), 2)
        for item in highlights:
            self.assertEqual(raw[item["char_start"] : item["char_end"]], item["surface"])

    def test_orphan_combining_mark_and_overlong_token_boundary(self) -> None:
        raw = "\u0301 " + ("A" * 80) + "e\u0301 电池"
        result = self.service.tokenize(raw)

        self.assertTrue(result.offsets_verified)
        self.assertTrue(any(w.startswith("orphan_combining_mark") for w in result.warnings))
        self.assertTrue(any(w.startswith("truncated_overlong_token") for w in result.warnings))
        for span in result.spans:
            self.assertEqual(raw[span.char_start : span.char_end], span.surface)

    def test_structured_spec_facts_extraction_and_prefill_hs_codes(self) -> None:
        """结构化抽取重量/电压规格事实并保留原文偏移；同时识别预填税号片段。"""
        raw = "Li-ion电池 3.7V/２０００ｍＡｈ 15kg 8507.60 便携设备用锂电芯"
        result = self.service.tokenize(raw)

        self.assertTrue(result.offsets_verified)
        self.assertEqual(result.prefilled_hs_codes, ("8507.60",))
        by_kind = {(f.kind, f.surface): f for f in result.spec_facts}
        weight = by_kind[("weight", "15kg")]
        voltage = by_kind[("voltage", "3.7V")]
        self.assertAlmostEqual(weight.normalized_value, 15000.0, places=6)  # 归一到克
        self.assertEqual(weight.normalized_unit, "g")
        self.assertAlmostEqual(voltage.normalized_value, 3.7, places=6)
        self.assertEqual(voltage.normalized_unit, "v")
        # 规格事实偏移必须精确回切原文
        for fact in (weight, voltage):
            self.assertEqual(raw[fact.char_start : fact.char_end], fact.surface)

    def test_prefill_spec_value_normalization(self) -> None:
        """预填重量/电压转换为统一物理单位（千克->克，伏->伏）且拒绝非法单位。"""
        from freight_hs_query.token_offsets.span_tokenizer import spec_fact_from_value

        w = spec_fact_from_value("weight", 2.5, "kg")
        v = spec_fact_from_value("voltage", 48.0, "v")
        mv = spec_fact_from_value("voltage", 1200.0, "mv")
        self.assertAlmostEqual(w.normalized_value, 2500.0, places=6)
        self.assertEqual(w.normalized_unit, "g")
        self.assertEqual(v.normalized_unit, "v")
        self.assertAlmostEqual(mv.normalized_value, 1.2, places=6)
        with self.assertRaises(ValueError):
            spec_fact_from_value("weight", 1.0, "v")
        with self.assertRaises(ValueError):
            spec_fact_from_value("voltage", float("nan"), "v")


if __name__ == "__main__":
    unittest.main()
