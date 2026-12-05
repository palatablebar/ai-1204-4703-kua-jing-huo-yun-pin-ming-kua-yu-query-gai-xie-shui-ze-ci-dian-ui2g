"""M3 服务门面：税则纪元注册、冲突检测、乐观锁更新与跨模块活跃纪元查询。"""

from __future__ import annotations

from typing import Any

from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.contracts import (
    EpochNotFoundError,
    EpochRecord,
    EpochRegistrationResult,
    WindowOverlapConflict,
)
from freight_hs_query.effective_epoch.epoch_ledger import EpochLedger, row_to_epoch


class EffectiveEpochService:
    """税则年度纪元生效窗管理与版本传播服务。"""

    def __init__(self, vault: TariffVault) -> None:
        self.vault = vault
        self._ledger = EpochLedger(vault)

    def register_epoch(
        self,
        epoch_id: str,
        label: str,
        effective_from: str,
        effective_until: str | None = None,
        notes: str = "",
        initial_status: str = "STAGED",
    ) -> EpochRegistrationResult:
        """登记新纪元并自动执行时间窗重叠检测。"""
        return self._ledger.register(
            epoch_id=epoch_id,
            label=label,
            effective_from=effective_from,
            effective_until=effective_until,
            notes=notes,
            initial_status=initial_status,
        )

    def check_window_overlaps(
        self,
        candidate_epoch_id: str,
        effective_from: str,
        effective_until: str | None = None,
    ) -> tuple[WindowOverlapConflict, ...]:
        """预检候选生效窗是否与既有税则纪元重叠。"""
        return self._ledger.detect_overlaps(candidate_epoch_id, effective_from, effective_until)

    def update_epoch(
        self,
        epoch_id: str,
        expected_version: int,
        label: str | None = None,
        notes: str | None = None,
        effective_until: str | None = None,
    ) -> EpochRecord:
        """带乐观锁校验更新纪元元数据。"""
        return self._ledger.update_metadata_optimistic(
            epoch_id=epoch_id,
            expected_version=expected_version,
            label=label,
            notes=notes,
            effective_until=effective_until,
        )

    def activate_epoch(self, epoch_id: str, expected_version: int) -> EpochRecord:
        """校验乐观锁并激活目标税则纪元。"""
        return self._ledger.activate_optimistic(epoch_id=epoch_id, expected_version=expected_version)

    def rollback_to_epoch(self, target_epoch_id: str, expected_version: int) -> EpochRecord:
        """回滚当前活跃纪元并恢复目标历史纪元。"""
        return self._ledger.rollback_to_epoch(
            target_epoch_id=target_epoch_id,
            expected_version=expected_version,
        )

    def get_epoch(self, epoch_id: str) -> EpochRecord:
        """读取指定纪元详情，不存在时抛出 EpochNotFoundError。"""
        row = self.vault.get_epoch_row(epoch_id)
        if row is None:
            raise EpochNotFoundError(f"Epoch not found: {epoch_id}")
        return row_to_epoch(row)

    def get_active_epoch(self) -> EpochRecord:
        """读取当前全链路生效的 ACTIVE 税则纪元。"""
        row = self.vault.get_active_epoch_row()
        if row is None:
            raise EpochNotFoundError("No ACTIVE tariff epoch is configured")
        return row_to_epoch(row)

    def list_epochs(self) -> list[EpochRecord]:
        """列出全部税则纪元。"""
        return [row_to_epoch(row) for row in self.vault.list_epoch_rows()]

    def list_audit_trail(self, epoch_id: str | None = None) -> list[dict[str, Any]]:
        """获取纪元状态流转审计日志。"""
        return self.vault.list_audit_events(epoch_id)
