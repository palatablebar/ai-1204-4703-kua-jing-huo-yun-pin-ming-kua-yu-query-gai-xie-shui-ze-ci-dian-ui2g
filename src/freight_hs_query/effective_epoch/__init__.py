"""M3: 税则年度纪元生效窗管理、重叠冲突检测与乐观锁版本控制模块。"""

from __future__ import annotations

from freight_hs_query.effective_epoch.contracts import (
    EpochNotFoundError,
    EpochOverlapConflictError,
    EpochRecord,
    EpochRegistrationResult,
    InvalidEpochWindowError,
    StaleVersionError,
    WindowOverlapConflict,
)
from freight_hs_query.effective_epoch.service import EffectiveEpochService

__all__ = [
    "EffectiveEpochService",
    "EpochNotFoundError",
    "EpochOverlapConflictError",
    "EpochRecord",
    "EpochRegistrationResult",
    "InvalidEpochWindowError",
    "StaleVersionError",
    "WindowOverlapConflict",
]
