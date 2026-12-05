"""M2: 多语种贸易品名同义等价类词典与 HS 税则术语归并模块。"""

from __future__ import annotations

from freight_hs_query.tariff_glossary.contracts import (
    GlossarySnapshot,
    SynonymEdge,
    SynsetCluster,
    SynsetMember,
)
from freight_hs_query.tariff_glossary.service import TariffGlossaryService

__all__ = [
    "GlossarySnapshot",
    "SynonymEdge",
    "SynsetCluster",
    "SynsetMember",
    "TariffGlossaryService",
]
