"""M4 公开数据契约：双语扩展配置、扩展词图节点与纪元绑定扩展结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from freight_hs_query.token_offsets.contracts import SpecFact


@dataclass(frozen=True)
class ExpansionConfig:
    """双语查询扩展参数（任意参数变化都将改变 config_digest 并触发旧缓存失效）。"""

    max_synonyms_per_term: int = 8
    cross_lingual_decay: float = 0.85
    abbrev_expansion_weight: float = 0.90
    exact_term_weight: float = 1.0
    include_sub_tokens: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_synonyms_per_term": self.max_synonyms_per_term,
            "cross_lingual_decay": round(float(self.cross_lingual_decay), 6),
            "abbrev_expansion_weight": round(float(self.abbrev_expansion_weight), 6),
            "exact_term_weight": round(float(self.exact_term_weight), 6),
            "include_sub_tokens": self.include_sub_tokens,
        }


@dataclass(frozen=True)
class ExpandedTermNode:
    """扩展词图中的单个双语候选词项及其来源与衰减权重。"""

    term: str
    source_term: str
    lang: str
    weight: float
    origin: str
    synset_id: str | None = None
    hs_hints: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "source_term": self.source_term,
            "lang": self.lang,
            "weight": round(self.weight, 6),
            "origin": self.origin,
            "synset_id": self.synset_id,
            "hs_hints": list(self.hs_hints),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExpandedTermNode":
        return cls(
            term=str(payload["term"]),
            source_term=str(payload["source_term"]),
            lang=str(payload["lang"]),
            weight=float(payload["weight"]),
            origin=str(payload["origin"]),
            synset_id=payload.get("synset_id"),
            hs_hints=tuple(str(h) for h in payload.get("hs_hints", [])),
        )


@dataclass(frozen=True)
class ExpansionLattice:
    """绑定税则纪元与配置指纹的完整双语查询扩展词图。"""

    raw_query: str
    normalized_query: str
    epoch_id: str
    epoch_lock_version: int
    glossary_revision: int
    glossary_digest: str
    config_digest: str
    cache_status: str
    invalidated_entries: int
    nodes: tuple[ExpandedTermNode, ...]
    matched_synsets: tuple[str, ...]
    hs_hint_weights: dict[str, float]
    lexical_terms: tuple[str, ...]
    spec_facts: tuple[SpecFact, ...] = field(default_factory=tuple)
    prefilled_hs_codes: tuple[str, ...] = field(default_factory=tuple)

    def weighted_terms(self) -> dict[str, float]:
        """返回去重后的扩展词项最大权重映射，供下游检索打分使用。"""
        weights: dict[str, float] = {}
        for node in self.nodes:
            prev = weights.get(node.term, 0.0)
            if node.weight > prev:
                weights[node.term] = node.weight
        return weights

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "epoch_id": self.epoch_id,
            "epoch_lock_version": self.epoch_lock_version,
            "glossary_revision": self.glossary_revision,
            "glossary_digest": self.glossary_digest,
            "config_digest": self.config_digest,
            "cache_status": self.cache_status,
            "invalidated_entries": self.invalidated_entries,
            "nodes": [node.to_dict() for node in self.nodes],
            "matched_synsets": list(self.matched_synsets),
            "hs_hint_weights": {k: round(v, 6) for k, v in sorted(self.hs_hint_weights.items())},
            "lexical_terms": list(self.lexical_terms),
            "spec_facts": [fact.to_dict() for fact in self.spec_facts],
            "prefilled_hs_codes": list(self.prefilled_hs_codes),
        }

    @classmethod
    def from_cached_payload(
        cls,
        payload: dict[str, Any],
        raw_query: str,
        epoch_lock_version: int,
        cache_status: str,
        invalidated_entries: int = 0,
    ) -> "ExpansionLattice":
        return cls(
            raw_query=raw_query,
            normalized_query=str(payload["normalized_query"]),
            epoch_id=str(payload["epoch_id"]),
            epoch_lock_version=epoch_lock_version,
            glossary_revision=int(payload["glossary_revision"]),
            glossary_digest=str(payload["glossary_digest"]),
            config_digest=str(payload["config_digest"]),
            cache_status=cache_status,
            invalidated_entries=invalidated_entries,
            nodes=tuple(ExpandedTermNode.from_dict(item) for item in payload.get("nodes", [])),
            matched_synsets=tuple(str(s) for s in payload.get("matched_synsets", [])),
            hs_hint_weights={str(k): float(v) for k, v in payload.get("hs_hint_weights", {}).items()},
            lexical_terms=tuple(str(t) for t in payload.get("lexical_terms", [])),
            spec_facts=tuple(SpecFact.from_dict(item) for item in payload.get("spec_facts", [])),
            prefilled_hs_codes=tuple(str(c) for c in payload.get("prefilled_hs_codes", [])),
        )
