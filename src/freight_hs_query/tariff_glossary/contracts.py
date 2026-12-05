"""M2 公开数据契约：双语同义边、归并等价类簇与词典版本快照。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SynonymEdge:
    """跨境贸易双语品名同义关系边。"""

    term_a: str
    term_b: str
    lang_a: str = "zh"
    lang_b: str = "en"
    weight: float = 0.95
    hs_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "term_a": self.term_a,
            "term_b": self.term_b,
            "lang_a": self.lang_a,
            "lang_b": self.lang_b,
            "weight": self.weight,
            "hs_hint": self.hs_hint,
        }


@dataclass(frozen=True)
class SynsetMember:
    """等价类中的单个术语成员。"""

    normalized_term: str
    surface_term: str
    lang: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalized_term": self.normalized_term,
            "surface_term": self.surface_term,
            "lang": self.lang,
        }


@dataclass(frozen=True)
class SynsetCluster:
    """顺序无关归并产出的多语种同义等价类。"""

    synset_id: str
    canonical_term: str
    members: tuple[SynsetMember, ...]
    hs_hints: tuple[str, ...] = field(default_factory=tuple)

    def member_terms(self) -> tuple[str, ...]:
        return tuple(member.normalized_term for member in self.members)

    def to_dict(self) -> dict[str, Any]:
        return {
            "synset_id": self.synset_id,
            "canonical_term": self.canonical_term,
            "members": [member.to_dict() for member in self.members],
            "hs_hints": list(self.hs_hints),
        }


@dataclass(frozen=True)
class GlossarySnapshot:
    """绑定税则纪元的词典归并结果与确定性内容指纹。"""

    epoch_id: str
    glossary_revision: int
    glossary_digest: str
    clusters: tuple[SynsetCluster, ...]
    edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "glossary_revision": self.glossary_revision,
            "glossary_digest": self.glossary_digest,
            "edge_count": self.edge_count,
            "cluster_count": len(self.clusters),
            "clusters": [cluster.to_dict() for cluster in self.clusters],
        }
