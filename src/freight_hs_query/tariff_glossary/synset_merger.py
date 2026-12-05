"""顺序无关的并查集多语同义等价类归并引擎（TRAP-22）。"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from freight_hs_query.tariff_glossary.contracts import (
    SynonymEdge,
    SynsetCluster,
    SynsetMember,
)

LANG_PRIORITY = {"zh": 0, "en": 1, "abbrev": 2}
SPACE_RE = re.compile(r"\s+")


def normalize_glossary_term(term: str) -> str:
    """对词典术语执行 NFKC、去冗余空白与大小写折叠，保证多语键一致。"""
    folded = unicodedata.normalize("NFKC", str(term)).strip()
    folded = SPACE_RE.sub(" ", folded)
    return folded.casefold()


def _lang_rank(lang: str) -> int:
    return LANG_PRIORITY.get(lang.lower().strip(), 9)


class _DisjointSet:
    """路径压缩 + 确定性字典序按根合并的并查集。"""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        curr = item
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        r_left = self.find(left)
        r_right = self.find(right)
        if r_left == r_right:
            return
        if r_left < r_right:
            self._parent[r_right] = r_left
        else:
            self._parent[r_left] = r_right

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for item in sorted(self._parent):
            root = self.find(item)
            groups.setdefault(root, []).append(item)
        return groups


class SynsetMerger:
    """将任意顺序输入的多语同义边归并为确定性等价类集合，代表元与 ID 严格顺序无关。"""

    def merge(self, edges: list[SynonymEdge]) -> tuple[tuple[SynsetCluster, ...], str]:
        dsu = _DisjointSet()
        observed_surfaces: dict[str, set[str]] = {}
        observed_langs: dict[str, set[str]] = {}
        term_hs_hints: dict[str, set[str]] = {}

        for edge in edges:
            norm_a = normalize_glossary_term(edge.term_a)
            norm_b = normalize_glossary_term(edge.term_b)
            if not norm_a or not norm_b:
                continue
            dsu.union(norm_a, norm_b)
            observed_surfaces.setdefault(norm_a, set()).add(edge.term_a.strip())
            observed_surfaces.setdefault(norm_b, set()).add(edge.term_b.strip())
            observed_langs.setdefault(norm_a, set()).add(edge.lang_a.strip().lower() or "en")
            observed_langs.setdefault(norm_b, set()).add(edge.lang_b.strip().lower() or "en")
            if edge.hs_hint.strip():
                term_hs_hints.setdefault(norm_a, set()).add(edge.hs_hint.strip())
                term_hs_hints.setdefault(norm_b, set()).add(edge.hs_hint.strip())

        clusters: list[SynsetCluster] = []
        for members_norm in dsu.components().values():
            sorted_norms = sorted(set(members_norm))
            member_objs: list[SynsetMember] = []
            hs_union: set[str] = set()
            for norm in sorted_norms:
                best_lang = min(observed_langs.get(norm, {"en"}), key=lambda lg: (_lang_rank(lg), lg))
                best_surface = min(observed_surfaces.get(norm, {norm}))
                member_objs.append(
                    SynsetMember(
                        normalized_term=norm,
                        surface_term=best_surface,
                        lang=best_lang,
                    )
                )
                hs_union.update(term_hs_hints.get(norm, set()))

            canonical_member = min(
                member_objs,
                key=lambda m: (_lang_rank(m.lang), len(m.normalized_term), m.normalized_term),
            )
            synset_fingerprint = "|".join(sorted_norms)
            synset_id = "SYN-" + hashlib.sha256(synset_fingerprint.encode("utf-8")).hexdigest()[:10]
            clusters.append(
                SynsetCluster(
                    synset_id=synset_id,
                    canonical_term=canonical_member.normalized_term,
                    members=tuple(sorted(member_objs, key=lambda m: (_lang_rank(m.lang), m.normalized_term))),
                    hs_hints=tuple(sorted(hs_union)),
                )
            )

        clusters.sort(key=lambda c: (c.canonical_term, c.synset_id))
        digest_payload = "\n".join(
            f"{c.synset_id}:{c.canonical_term}:{','.join(c.member_terms())}:{','.join(c.hs_hints)}"
            for c in clusters
        )
        glossary_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
        return tuple(clusters), glossary_digest
