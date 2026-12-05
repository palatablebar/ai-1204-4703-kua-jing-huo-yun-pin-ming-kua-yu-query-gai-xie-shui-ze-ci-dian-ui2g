"""M3 单元测试：税则年度纪元生效窗重叠检测与乐观锁防陈旧写入（TRAP-25 / TRAP-26）。"""

from __future__ import annotations

import unittest

from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.contracts import (
    EpochOverlapConflictError,
    InvalidEpochWindowError,
    StaleVersionError,
)
from freight_hs_query.effective_epoch.service import EffectiveEpochService


class TestEffectiveEpoch(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.service = EffectiveEpochService(self.vault)

    def tearDown(self) -> None:
        self.vault.close()

    def test_trap_25_adjacent_half_open_windows_do_not_conflict(self) -> None:
        """TRAP-25: 半开区间 [2025-01-01, 2026-01-01) 与 [2026-01-01, 2027-01-01) 边界贴合不重叠。"""
        r1 = self.service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        r2 = self.service.register_epoch(
            "HS-2026-CN", "2026增补", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"
        )
        self.assertFalse(r1.has_conflict)
        self.assertFalse(r2.has_conflict)
        self.assertEqual(r1.epoch.status, "STAGED")
        self.assertEqual(r2.epoch.status, "STAGED")

    def test_trap_25_overlapping_window_marked_and_blocked_from_activation(self) -> None:
        """TRAP-25: 生效窗存在真重叠时自动标记 CONFLICT_OVERLAP，且激活阶段强制拦截。"""
        self.service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        self.service.register_epoch(
            "HS-2026-CN", "2026增补", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"
        )
        conflict_reg = self.service.register_epoch(
            "HS-2025-MID-CONFLICT",
            "年中重叠测试",
            "2025-06-01T00:00:00Z",
            "2026-03-01T00:00:00Z",
        )
        self.assertTrue(conflict_reg.has_conflict)
        self.assertEqual(conflict_reg.epoch.status, "CONFLICT_OVERLAP")
        peers = {c.existing_epoch_id for c in conflict_reg.conflicts}
        self.assertEqual(peers, {"HS-2025-CN", "HS-2026-CN"})

        with self.assertRaises(EpochOverlapConflictError):
            self.service.activate_epoch(
                "HS-2025-MID-CONFLICT", expected_version=conflict_reg.epoch.lock_version
            )

    def test_trap_25_open_ended_window_overlap_detected(self) -> None:
        """TRAP-25: 开放结束时间（effective_until=None）与后续纪元同样触发重叠检测。"""
        self.service.register_epoch(
            "HS-OPEN-2025", "开放窗口", "2025-01-01T00:00:00Z", None
        )
        overlap = self.service.register_epoch(
            "HS-2026-LATE", "2026后续", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"
        )
        self.assertTrue(overlap.has_conflict)
        self.assertEqual(overlap.epoch.status, "CONFLICT_OVERLAP")

    def test_trap_26_optimistic_lock_rejects_stale_metadata_write(self) -> None:
        """TRAP-26: 并发或陈旧提交携带过期 lock_version 时必须抛出 StaleVersionError，保留最新提交。"""
        reg = self.service.register_epoch(
            "HS-2025-CN", "2025初始", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        v1 = reg.epoch.lock_version
        updated = self.service.update_epoch("HS-2025-CN", expected_version=v1, notes="审核人A修订")
        self.assertEqual(updated.lock_version, v1 + 1)
        self.assertEqual(updated.notes, "审核人A修订")

        # 审核人B携带陈旧版本号 v1 提交覆盖，应被乐观锁拒绝
        with self.assertRaises(StaleVersionError) as ctx:
            self.service.update_epoch("HS-2025-CN", expected_version=v1, notes="审核人B陈旧覆盖")
        self.assertEqual(ctx.exception.expected_version, v1)
        self.assertEqual(ctx.exception.actual_version, v1 + 1)

        latest = self.service.get_epoch("HS-2025-CN")
        self.assertEqual(latest.notes, "审核人A修订")

    def test_trap_26_activate_and_rollback_with_optimistic_lock(self) -> None:
        """TRAP-26: 纪元激活与回滚均强制校验乐观锁并自动退役/回滚前序活跃纪元。"""
        r25 = self.service.register_epoch(
            "HS-2025-CN", "2025", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        r26 = self.service.register_epoch(
            "HS-2026-CN", "2026", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"
        )
        act25 = self.service.activate_epoch("HS-2025-CN", expected_version=r25.epoch.lock_version)
        self.assertEqual(act25.status, "ACTIVE")

        # 用错误版本号激活 2026 应失败
        with self.assertRaises(StaleVersionError):
            self.service.activate_epoch("HS-2026-CN", expected_version=99)

        act26 = self.service.activate_epoch("HS-2026-CN", expected_version=r26.epoch.lock_version)
        self.assertEqual(act26.status, "ACTIVE")
        retired25 = self.service.get_epoch("HS-2025-CN")
        self.assertEqual(retired25.status, "RETIRED")

        # 回滚恢复 2025
        restored25 = self.service.rollback_to_epoch("HS-2025-CN", expected_version=retired25.lock_version)
        self.assertEqual(restored25.status, "ACTIVE")
        self.assertEqual(self.service.get_epoch("HS-2026-CN").status, "ROLLED_BACK")

    def test_invalid_reversed_window_rejected(self) -> None:
        with self.assertRaises(InvalidEpochWindowError):
            self.service.register_epoch(
                "HS-BAD", "起止倒挂", "2026-01-01T00:00:00Z", "2025-01-01T00:00:00Z"
            )


if __name__ == "__main__":
    unittest.main()
