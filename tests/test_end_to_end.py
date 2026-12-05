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


if __name__ == "__main__":
    unittest.main()
