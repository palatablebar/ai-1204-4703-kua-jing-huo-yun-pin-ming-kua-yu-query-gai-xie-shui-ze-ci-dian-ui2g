"""M4: 绑定税则纪元的双语查询扩展词图构建与缓存版本指纹校验模块。"""

from __future__ import annotations

from freight_hs_query.bilingual_expand.contracts import (
    ExpandedTermNode,
    ExpansionConfig,
    ExpansionLattice,
)
from freight_hs_query.bilingual_expand.service import BilingualExpandService

__all__ = [
    "BilingualExpandService",
    "ExpandedTermNode",
    "ExpansionConfig",
    "ExpansionLattice",
]
