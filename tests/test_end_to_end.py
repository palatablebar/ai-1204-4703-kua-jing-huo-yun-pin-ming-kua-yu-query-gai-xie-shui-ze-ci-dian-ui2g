"""端到端集成测试：CLI 子命令、HTTP 路由分发、脏数据降级与 SQLite WAL 跨模块纪元传播。"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from freight_hs_query.cli import FreightHsRuntime, main as cli_main, run_degraded_scenario, run_demo_scenario
from freight_hs_query.server import dispatch_request


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "tariff_vault.sqlite3"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_sqlite_wal_cross_module_epoch_propagation_and_rollback(self) -> None:
        """验证 SQLite WAL 模式下 effective_epoch -> bilingual_expand -> heading_ranker -> customs_trace 全链路传播与回滚。"""
        runtime = FreightHsRuntime(self.db_path)
        try:
            self.assertEqual(runtime.vault.journal_mode(), "wal")
            runtime.seed_from_sample_data()

            q_ssb = "半固态电芯 SSB cell 3.85V solid-state li-ion battery"
            r_2025 = runtime.process_declaration(q_ssb, declaration_id="E2E-2025")
            self.assertEqual(r_2025["active_epoch"]["epoch_id"], "HS-2025-CN")
            self.assertTrue(r_2025["trace_receipt"]["epoch_proof"]["is_consistent"])
            self.assertNotEqual(r_2025["gate_decision"]["recommended_hs_code"], "8507.61")

            # 激活 2026 税则纪元 -> 扩展缓存自动失效并命中新细目 8507.61
            ep26 = runtime.epoch_service.get_epoch("HS-2026-CN")
            runtime.epoch_service.activate_epoch("HS-2026-CN", expected_version=ep26.lock_version)

            r_2026 = runtime.process_declaration(q_ssb, declaration_id="E2E-2026")
            self.assertEqual(r_2026["active_epoch"]["epoch_id"], "HS-2026-CN")
            self.assertEqual(r_2026["expansion_lattice"]["cache_status"], "INVALIDATED_EPOCH_CHANGE")
            self.assertEqual(r_2026["gate_decision"]["recommended_hs_code"], "8507.61")
            self.assertTrue(r_2026["trace_receipt"]["epoch_proof"]["is_consistent"])

            # 回滚至 2025 税则纪元 -> 再次作废 2026 缓存并恢复 2025 税目集合
            ep25 = runtime.epoch_service.get_epoch("HS-2025-CN")
            runtime.epoch_service.rollback_to_epoch("HS-2025-CN", expected_version=ep25.lock_version)

            r_rolled = runtime.process_declaration(q_ssb, declaration_id="E2E-ROLLBACK")
            self.assertEqual(r_rolled["active_epoch"]["epoch_id"], "HS-2025-CN")
            self.assertEqual(r_rolled["expansion_lattice"]["cache_status"], "INVALIDATED_EPOCH_CHANGE")
            self.assertNotEqual(r_rolled["gate_decision"]["top_candidate_hs_code"], "8507.61")
            self.assertTrue(r_rolled["trace_receipt"]["epoch_proof"]["is_consistent"])
        finally:
            runtime.close()

    def test_demo_and_degraded_scenarios_end_to_end(self) -> None:
        demo_out = run_demo_scenario(self.db_path)
        self.assertEqual(demo_out["journal_mode"], "wal")
        for item in demo_out["baseline_queries"]:
            self.assertEqual(item["decision"], "AUTO_PASS")
            self.assertEqual(item["recommended_hs"], item["expected_hs"])

        probe = demo_out["epoch_transition_probe"]
        self.assertEqual(probe["pre_2026_first_cache"], "MISS")
        self.assertEqual(probe["pre_2026_repeat_cache"], "HIT")
        self.assertEqual(probe["post_2026_cache"], "INVALIDATED_EPOCH_CHANGE")
        self.assertEqual(probe["post_2026_recommended_hs"], "8507.61")
        self.assertEqual(probe["sic_2026_recommended_hs"], "8504.41")
        self.assertTrue(demo_out["overlap_conflict_probe"]["has_conflict"])
        self.assertTrue(demo_out["trace_integrity"]["all_proofs_consistent"])

        degraded_db = Path(self._tmpdir.name) / "degraded.sqlite3"
        deg_out = run_degraded_scenario(degraded_db)
        by_id = {c["case_id"]: c for c in deg_out["cases"]}
        self.assertTrue(by_id["DIRTY-001"]["offsets_verified"])
        self.assertEqual(by_id["DIRTY-001"]["top_candidate_hs_code"], "7318.15")
        self.assertEqual(by_id["DIRTY-002"]["decision"], "MANUAL_REVIEW")
        self.assertEqual(by_id["DIRTY-003"]["decision"], "MANUAL_REVIEW")
        self.assertTrue(by_id["DIRTY-003"]["ood_flagged"])
        self.assertEqual(by_id["DIRTY-004"]["decision"], "MANUAL_REVIEW")
        self.assertEqual(by_id["DIRTY-005"]["decision"], "MANUAL_REVIEW")

    def test_http_dispatch_routes_and_optimistic_lock_conflict(self) -> None:
        runtime = FreightHsRuntime(self.db_path)
        try:
            runtime.seed_from_sample_data()

            st_health, body_health = dispatch_request(runtime, "GET", "/healthz")
            self.assertEqual(st_health, 200)
            self.assertEqual(body_health["active_epoch_id"], "HS-2025-CN")

            st_routes, body_routes = dispatch_request(runtime, "GET", "/routes")
            self.assertEqual(st_routes, 200)
            self.assertGreaterEqual(len(body_routes["routes"]), 8)

            st_rw, body_rw = dispatch_request(
                runtime,
                "POST",
                "/api/rewrite",
                {"query": "10G SFP+ module 万兆光收发器", "declaration_id": "HTTP-001"},
            )
            self.assertEqual(st_rw, 200)
            self.assertEqual(body_rw["gate_decision"]["recommended_hs_code"], "8517.62")
            trace_id = body_rw["trace_id"]

            st_tr, body_tr = dispatch_request(runtime, "GET", f"/api/traces/{trace_id}")
            self.assertEqual(st_tr, 200)
            self.assertEqual(body_tr["declaration_id"], "HTTP-001")

            # 重叠窗口登记返回 409 CONFLICT
            st_ov, body_ov = dispatch_request(
                runtime,
                "POST",
                "/api/epochs",
                {
                    "epoch_id": "HS-OVERLAP-API",
                    "label": "重叠测试",
                    "effective_from": "2025-07-01T00:00:00Z",
                    "effective_until": "2026-02-01T00:00:00Z",
                },
            )
            self.assertEqual(st_ov, 409)
            self.assertTrue(body_ov["has_conflict"])

            # 陈旧版本号激活返回 409 CONFLICT
            st_stale, _ = dispatch_request(
                runtime,
                "POST",
                "/api/epochs/activate",
                {"epoch_id": "HS-2026-CN", "expected_version": 999},
            )
            self.assertEqual(st_stale, 409)

            # 正确版本号激活 2026 纪元成功
            ep26 = runtime.epoch_service.get_epoch("HS-2026-CN")
            st_act, body_act = dispatch_request(
                runtime,
                "POST",
                "/api/epochs/activate",
                {"epoch_id": "HS-2026-CN", "expected_version": ep26.lock_version},
            )
            self.assertEqual(st_act, 200)
            self.assertEqual(body_act["active_epoch"]["epoch_id"], "HS-2026-CN")

            st_cache, body_cache = dispatch_request(runtime, "GET", "/api/cache/stats")
            self.assertEqual(st_cache, 200)
            self.assertEqual(body_cache["total_entries"], 0)
        finally:
            runtime.close()

    def test_cli_subcommands_rewrite_activate_and_trace(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["--db", str(self.db_path), "rewrite", "--seed", "--query", "Li-ion电池 3.7V", "--declaration-id", "CLI-1"]
            )
        self.assertEqual(rc, 0)
        rew_payload = json.loads(buf.getvalue())
        self.assertEqual(rew_payload["gate_decision"]["recommended_hs_code"], "8507.60")
        trace_id = rew_payload["trace_id"]

        buf_tr = io.StringIO()
        with redirect_stdout(buf_tr):
            rc_tr = cli_main(["--db", str(self.db_path), "trace", "--trace-id", trace_id])
        self.assertEqual(rc_tr, 0)
        tr_payload = json.loads(buf_tr.getvalue())
        self.assertEqual(tr_payload["trace_id"], trace_id)

        buf_act = io.StringIO()
        with redirect_stdout(buf_act):
            rc_act = cli_main(
                ["--db", str(self.db_path), "activate-epoch", "--epoch-id", "HS-2026-CN", "--expected-version", "1"]
            )
        self.assertEqual(rc_act, 0)
        act_payload = json.loads(buf_act.getvalue())
        self.assertEqual(act_payload["active_epoch"]["status"], "ACTIVE")

    def test_prefilled_hs_and_physical_limits_through_entry_points(self) -> None:
        """预填税号提速须核对品名主判；重量/电压超限候选降级；证据落溯源单并可经现有入口检索。"""
        runtime = FreightHsRuntime(self.db_path)
        try:
            runtime.seed_from_sample_data()
            query = "Li-ion电池 3.7V 便携设备用锂电芯"

            # 1. 预填税号与品名主判严重背离 -> 不可自动放行，追踪单一致
            st_bad, bad = dispatch_request(
                runtime,
                "POST",
                "/api/rewrite",
                {"query": query, "declaration_id": "PREF-BAD", "prefilled_hs_code": "7318.15"},
            )
            self.assertEqual(st_bad, 200)
            self.assertEqual(bad["gate_decision"]["decision"], "MANUAL_REVIEW")
            self.assertIn("PREFILL_NAME_SEVERE_DISAGREE", bad["gate_decision"]["rejection_reasons"])
            self.assertEqual(bad["ranking"]["prefill_alignment"], "SEVERE_DISAGREE")
            ev = bad["trace_receipt"]["expansion_evidence"]
            self.assertEqual(ev["prefilled_hs_codes"], ["7318.15"])
            self.assertEqual(ev["prefill_alignment"], "SEVERE_DISAGREE")

            # 2. 重量超限 -> 目标税目降级且失去高置信资格，结论转人工复核
            st_w, w = dispatch_request(
                runtime,
                "POST",
                "/api/rewrite",
                {
                    "query": "便携式笔记本电脑 14inch laptop",
                    "declaration_id": "PHYS-W",
                    "prefilled": {"weight_kg": 15.0},
                },
            )
            self.assertEqual(st_w, 200)
            laptop = next(
                (c for c in w["ranking"]["candidates"] if c["hs_code"] == "8471.30"),
                None,
            )
            # 8471.30 上限 10kg，15kg 越限；若仍在候选中必须降级
            if laptop is not None:
                self.assertFalse(laptop["eligible_for_high_confidence"])
                self.assertTrue(laptop["physical_violations"])
            self.assertEqual(w["gate_decision"]["decision"], "MANUAL_REVIEW")
            self.assertIn(
                "WEIGHT_EXCEEDS_HEADING_LIMIT", " ".join(w["ranking"]["physical_disqualifications"])
            )
            self.assertTrue(w["trace_receipt"]["expansion_evidence"]["physical_disqualifications"])

            # 3. 预填税号对齐 + 电压在限内 -> 自动放行（常规件提速）
            st_ok, ok = dispatch_request(
                runtime,
                "POST",
                "/api/rewrite",
                {
                    "query": query,
                    "declaration_id": "PREF-OK",
                    "prefilled": {"hs_code": "8507.60", "voltage_v": 3.7},
                },
            )
            self.assertEqual(st_ok, 200)
            self.assertEqual(ok["gate_decision"]["decision"], "AUTO_PASS")
            self.assertEqual(ok["gate_decision"]["recommended_hs_code"], "8507.60")
            self.assertEqual(ok["ranking"]["prefill_alignment"], "ALIGNED")

            # 4. 追踪单可通过既有 GET /api/traces/{id} 入口检索到溯源证据
            trace_id = bad["trace_id"]
            st_tr, tr = dispatch_request(runtime, "GET", f"/api/traces/{trace_id}")
            self.assertEqual(st_tr, 200)
            self.assertEqual(tr["declaration_id"], "PREF-BAD")
            self.assertEqual(tr["expansion_evidence"]["prefill_alignment"], "SEVERE_DISAGREE")
        finally:
            runtime.close()

    def test_cli_rewrite_prefilled_flags(self) -> None:
        """CLI rewrite 支持预填税号/重量/电压参数并输出溯源证据。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--db",
                    str(self.db_path),
                    "rewrite",
                    "--seed",
                    "--query",
                    "Li-ion电池 3.7V 便携设备用锂电芯",
                    "--prefilled-hs-code",
                    "7318.15",
                    "--weight-kg",
                    "50",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["gate_decision"]["decision"], "MANUAL_REVIEW")
        self.assertEqual(payload["ranking"]["prefill_alignment"], "SEVERE_DISAGREE")
        self.assertIn("PREFILL_NAME_SEVERE_DISAGREE", payload["gate_decision"]["rejection_reasons"])
        self.assertTrue(payload["ranking"]["physical_disqualifications"])


if __name__ == "__main__":
    unittest.main()
