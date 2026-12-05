"""M1: 报关品名中英混排切分与精确 Unicode 字符 Offset 映射模块。"""

from __future__ import annotations

from freight_hs_query.token_offsets.contracts import (
    TokenizationOptions,
    TokenizationResult,
    TokenSpan,
)
from freight_hs_query.token_offsets.service import TokenOffsetService

__all__ = [
    "TokenOffsetService",
    "TokenSpan",
    "TokenizationOptions",
    "TokenizationResult",
]
