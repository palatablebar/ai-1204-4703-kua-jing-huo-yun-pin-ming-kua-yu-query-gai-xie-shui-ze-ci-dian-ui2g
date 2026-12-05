"""M7 单元测试：跨模块税则纪元传播证明、纪元漂移拦截与追踪单 SQLite 持久化。"""

from __future__ import annotations

import unittest

from freight_hs_query.ambiguity_gate.contracts import CalibratedCandidate, GateDecision
from freight_hs_query.bilingual_expand.contracts import ExpandedTermNode, ExpansionLattice
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.customs_trace.service import CustomsTraceService
from freight_hs_query.effective_epoch.contracts import EpochRecord
from freight_hs_query.heading_ranker.contracts import HeadingCandidate, RankingResult
from freight_hs_query.token_offsets.contracts import SpecFact, TokenizationResult, TokenSpan


class TestCustomsTrace(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.service = CustomsTraceService(self.vault)

    def tearDown(self) -> None:
        self.vault.close()

    def _fixtures(
        self,
        active_epoch_id: str = "HS-2025-CN",
        lattice_epoch_id: str = "HS-2025-CN",
        ranker_epoch_id: str = "HS-2025-CN",
        lattice_digest: str = "digest2025aaaa",
    ) -> tuple[TokenizationResult, EpochRecord, ExpansionLattice, RankingResult, GateDecision]:
        tok = TokenizationResult(
            raw_text="Li-ion电池",
            normalized_query="li-ion 电池",
            spans=(
                TokenSpan(0, "Li-ion", "li-ion", 0, 6, "abbrev", "abbrev"),
                TokenSpan(1, "电池", "电池", 6, 8, "cjk", "zh"),
            ),
            offsets_verified=True,
        )
        ep = EpochRecord(
            epoch_id=active_epoch_id,
            label="2025基线",
            effective_from="2025-01-01T00:00:00Z",
            effective_until="2026-01-01T00:00:00Z",
            status="ACTIVE",
            lock_version=2,
            glossary_revision=3,
            glossary_digest="digest2025aaaa",
        )
        lat = ExpansionLattice(
            raw_query="Li-ion电池",
            normalized_query="li-ion 电池",
            epoch_id=lattice_epoch_id,
            epoch_lock_version=2,
            glossary_revision=3,
            glossary_digest=lattice_digest,
            config_digest="cfg1234567890",
            cache_status="MISS",
            invalidated_entries=0,
            nodes=(
                ExpandedTermNode("li-ion", "li-ion", "abbrev", 1.0, "original"),
                ExpandedTermNode("锂离子蓄电池", "li-ion", "zh", 0.9, "abbrev_expand", "SYN-1", ("8507.60",)),
            ),
            matched_synsets=("SYN-1",),
            hs_hint_weights={"8507.60": 1.0},
            lexical_terms=("li-ion", "锂离子蓄电池"),
        )
        cand = HeadingCandidate(
            rank=1,
            hs_code="8507.60",
            title_zh="锂离子蓄电池",
            title_en="Lithium-ion accumulators",
            duty_rate=0.08,
            bm25_score=4.2,
            semantic_cosine=0.96,
            lexical_rank=1.0,
            semantic_rank=1.0,
            lexical_quantile=1.0,
            semantic_quantile=1.0,
            fused_score=1.0,
            fused_logit=6.0,
            raw_probability=0.89,
            matched_terms=("li-ion", "锂离子蓄电池"),
        )
        rank = RankingResult(
            epoch_id=ranker_epoch_id,
            total_headings_evaluated=12,
            lexical_coverage=0.8,
            max_bm25_score=4.2,
            max_semantic_cosine=0.96,
            logsumexp_value=6.1,
            candidates=(cand,),
            all_logits=(6.0, 1.5),
        )
        gate = GateDecision(
            decision="AUTO_PASS",
            requires_manual_review=False,
            recommended_hs_code="8507.60",
            top_candidate_hs_code="8507.60",
            temperature_used=1.35,
            calibrated_confidence=0.82,
            top2_margin=0.64,
            normalized_entropy=0.25,
            ood_flagged=False,
            rejection_reasons=(),
            calibrated_candidates=(
                CalibratedCandidate(1, "8507.60", "锂离子蓄电池", 0.89, 0.82, 6.0),
            ),
        )
        return tok, ep, lat, rank, gate

    def test_record_and_retrieve_consistent_trace_receipt(self) -> None:
        tok, ep, lat, rank, gate = self._fixtures()
        receipt = self.service.record_trace("DEC-T1", tok, ep, lat, rank, gate)

        self.assertTrue(receipt.epoch_proof.is_consistent)
        self.assertEqual(receipt.decision, "AUTO_PASS")
        self.assertEqual(receipt.recommended_hs_code, "8507.60")
        self.assertEqual(len(receipt.proof_digest), 16)

        stored = self.service.get_trace(receipt.trace_id)
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored["declaration_id"], "DEC-T1")
        self.assertEqual(stored["proof_digest"], receipt.proof_digest)

    def test_epoch_drift_between_modules_forces_manual_review(self) -> None:
        tok, ep, lat, rank, gate = self._fixtures(
            active_epoch_id="HS-2026-CN",
            lattice_epoch_id="HS-2025-CN",
            ranker_epoch_id="HS-2025-CN",
        )
        receipt = self.service.record_trace("DEC-DRIFT", tok, ep, lat, rank, gate)

        self.assertFalse(receipt.epoch_proof.is_consistent)
        self.assertEqual(receipt.decision, "MANUAL_REVIEW")
        self.assertTrue(receipt.requires_manual_review)
        self.assertIsNone(receipt.recommended_hs_code)
        self.assertIn("EPOCH_DRIFT_DETECTED", receipt.rejection_reasons)
        self.assertGreaterEqual(len(receipt.epoch_proof.drift_alerts), 2)

    def test_glossary_digest_drift_detected_in_proof(self) -> None:
        tok, ep, lat, rank, gate = self._fixtures(lattice_digest="stale_digest_999")
        receipt = self.service.record_trace("DEC-GD", tok, ep, lat, rank, gate)

        self.assertFalse(receipt.epoch_proof.is_consistent)
        self.assertTrue(
            any(alert.startswith("GLOSSARY_DIGEST_MISMATCH") for alert in receipt.epoch_proof.drift_alerts)
        )

    def test_list_traces_filtering_by_epoch_and_decision(self) -> None:
        tok, ep, lat, rank, gate = self._fixtures()
        self.service.record_trace("DEC-A", tok, ep, lat, rank, gate)

        tok2, ep2, lat2, rank2, gate2 = self._fixtures(
            active_epoch_id="HS-2026-CN", lattice_epoch_id="HS-2025-CN", ranker_epoch_id="HS-2026-CN"
        )
        self.service.record_trace("DEC-B", tok2, ep2, lat2, rank2, gate2)

        auto_only = self.service.list_traces(decision="AUTO_PASS")
        manual_only = self.service.list_traces(decision="MANUAL_REVIEW")
        ep25_only = self.service.list_traces(epoch_id="HS-2025-CN")

        self.assertEqual(len(auto_only), 1)
        self.assertEqual(len(manual_only), 1)
        self.assertEqual(len(ep25_only), 1)

    def test_summarize_epoch_integrity_reports_inconsistency(self) -> None:
        tok, ep, lat, rank, gate = self._fixtures()
        self.service.record_trace("DEC-OK", tok, ep, lat, rank, gate)
        summary_ok = self.service.summarize_epoch_integrity()
        self.assertTrue(summary_ok["all_proofs_consistent"])
        self.assertEqual(summary_ok["total_traces"], 1)

        tok2, ep2, lat2, rank2, gate2 = self._fixtures(lattice_digest="mismatch")
        self.service.record_trace("DEC-BAD", tok2, ep2, lat2, rank2, gate2)
        summary_bad = self.service.summarize_epoch_integrity()
        self.assertFalse(summary_bad["all_proofs_consistent"])
        self.assertEqual(summary_bad["total_traces"], 2)

    def test_trace_receipt_records_prefill_and_spec_evidence(self) -> None:
        """追踪单须落溯源：预填税号、结构化规格事实、对齐结论与物理越限降级依据。"""
        tok, ep, lat, rank, gate = self._fixtures()
        spec = SpecFact(
            kind="weight",
            value=35.0,
            unit="kg",
            normalized_value=35000.0,
            normalized_unit="g",
            surface="35.0kg",
            char_start=-1,
            char_end=-1,
            token_index=-1,
            source="prefill",
        )
        lat = ExpansionLattice(
            raw_query=lat.raw_query,
            normalized_query=lat.normalized_query,
            epoch_id=lat.epoch_id,
            epoch_lock_version=lat.epoch_lock_version,
            glossary_revision=lat.glossary_revision,
            glossary_digest=lat.glossary_digest,
            config_digest=lat.config_digest,
            cache_status=lat.cache_status,
            invalidated_entries=lat.invalidated_entries,
            nodes=lat.nodes,
            matched_synsets=lat.matched_synsets,
            hs_hint_weights=lat.hs_hint_weights,
            lexical_terms=lat.lexical_terms,
            spec_facts=(spec,),
            prefilled_hs_codes=("8507.60",),
        )
        gate = GateDecision(
            decision="AUTO_PASS",
            requires_manual_review=False,
            recommended_hs_code="8507.60",
            top_candidate_hs_code="8507.60",
            temperature_used=1.35,
            calibrated_confidence=0.82,
            top2_margin=0.64,
            normalized_entropy=0.25,
            ood_flagged=False,
            rejection_reasons=(),
            calibrated_candidates=(CalibratedCandidate(1, "8507.60", "锂离子蓄电池", 0.89, 0.82, 6.0),),
            prefill_alignment="ALIGNED",
            prefill_severe=False,
            physical_disqualifications=("7318.15:WEIGHT_EXCEEDS_HEADING_LIMIT",),
        )
        receipt = self.service.record_trace("DEC-EVID", tok, ep, lat, rank, gate)

        stored = self.service.get_trace(receipt.trace_id)
        assert stored is not None
        ev = stored["expansion_evidence"]
        self.assertEqual(ev["prefilled_hs_codes"], ["8507.60"])
        self.assertEqual(ev["prefill_alignment"], "ALIGNED")
        self.assertEqual(ev["spec_facts"][0]["kind"], "weight")
        self.assertAlmostEqual(ev["spec_facts"][0]["normalized_value"], 35000.0, places=6)
        self.assertTrue(ev["physical_disqualifications"])

    def test_severe_prefill_disagreement_forces_manual_review_in_receipt(self) -> None:
        """即便门控误判放行，追踪单层须对预填严重背离兜底转人工复核。"""
        tok, ep, lat, rank, gate = self._fixtures()
        gate = GateDecision(
            decision="AUTO_PASS",
            requires_manual_review=False,
            recommended_hs_code="8507.60",
            top_candidate_hs_code="8507.60",
            temperature_used=1.35,
            calibrated_confidence=0.9,
            top2_margin=0.7,
            normalized_entropy=0.2,
            ood_flagged=False,
            rejection_reasons=(),
            calibrated_candidates=(CalibratedCandidate(1, "8507.60", "锂离子蓄电池", 0.9, 0.9, 6.0),),
            prefill_alignment="SEVERE_DISAGREE",
            prefill_severe=True,
            physical_disqualifications=(),
        )
        receipt = self.service.record_trace("DEC-SEV", tok, ep, lat, rank, gate)

        self.assertEqual(receipt.decision, "MANUAL_REVIEW")
        self.assertTrue(receipt.requires_manual_review)
        self.assertIsNone(receipt.recommended_hs_code)
        self.assertIn("PREFILL_NAME_SEVERE_DISAGREE", receipt.rejection_reasons)


if __name__ == "__main__":
    unittest.main()
