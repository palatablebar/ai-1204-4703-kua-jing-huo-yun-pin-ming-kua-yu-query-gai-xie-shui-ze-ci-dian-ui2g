"""M3 公开数据契约与领域异常：税则纪元记录、生效窗冲突报告与乐观锁异常。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class EpochNotFoundError(LookupError):
    """目标税则纪元不存在。"""


class InvalidEpochWindowError(ValueError):
    """税则纪元生效时间窗格式非法或起止时间倒挂。"""


class EpochOverlapConflictError(RuntimeError):
    """税则纪元生效时间窗与既有纪元存在重叠冲突，拒绝生效。"""

    def __init__(self, epoch_id: str, conflicts: tuple["WindowOverlapConflict", ...]) -> None:
        self.epoch_id = epoch_id
        self.conflicts = conflicts
        peers = ", ".join(item.existing_epoch_id for item in conflicts)
        super().__init__(f"Epoch {epoch_id} overlaps with existing window(s): {peers}")


class StaleVersionError(RuntimeError):
    """乐观锁版本号不匹配，拒绝陈旧提交覆盖最新税则状态（TRAP-26）。"""

    def __init__(self, epoch_id: str, expected_version: int, actual_version: int) -> None:
        self.epoch_id = epoch_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale optimistic lock for epoch {epoch_id}: "
            f"expected_version={expected_version}, actual_version={actual_version}"
        )


@dataclass(frozen=True)
class WindowOverlapConflict:
    """两个税则纪元生效窗之间的具体重叠区间。"""

    candidate_epoch_id: str
    existing_epoch_id: str
    overlap_start: str
    overlap_end: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_epoch_id": self.candidate_epoch_id,
            "existing_epoch_id": self.existing_epoch_id,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
        }


@dataclass(frozen=True)
class EpochRecord:
    """税则年度纪元状态与版本指纹记录。"""

    epoch_id: str
    label: str
    effective_from: str
    effective_until: str | None
    status: str
    lock_version: int
    glossary_revision: int
    glossary_digest: str
    notes: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "label": self.label,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "status": self.status,
            "lock_version": self.lock_version,
            "glossary_revision": self.glossary_revision,
            "glossary_digest": self.glossary_digest,
            "notes": self.notes,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EpochRegistrationResult:
    """纪元登记结果，包含是否触发时间窗重叠冲突标记。"""

    epoch: EpochRecord
    has_conflict: bool
    conflicts: tuple[WindowOverlapConflict, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch.to_dict(),
            "has_conflict": self.has_conflict,
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }
