"""M2 服务门面：管理税则双语同义词典持久化、顺序无关归并与多语反查。"""

from __future__ import annotations

import json
from typing import Any

from freight_hs_query.core.tariff_vault import TariffVault, utc_now_iso
from freight_hs_query.tariff_glossary.contracts import (
    GlossarySnapshot,
    SynonymEdge,
    SynsetCluster,
    SynsetMember,
)
from freight_hs_query.tariff_glossary.synset_merger import (
    SynsetMerger,
    normalize_glossary_term,
)


class TariffGlossaryService:
    """面向税则纪元的双语词典构建、持久化与等价类检索服务。"""

    def __init__(self, vault: TariffVault) -> None:
        self.vault = vault
        self._merger = SynsetMerger()

    def merge_edges_preview(self, edges: list[SynonymEdge]) -> tuple[tuple[SynsetCluster, ...], str]:
        """无副作用纯内存归并预览，用于校验输入顺序无关性。"""
        return self._merger.merge(edges)

    def ingest_edges(
        self,
        epoch_id: str,
        edges: list[SynonymEdge],
        replace_existing: bool = False,
    ) -> GlossarySnapshot:
        """写入指定税则纪元的双语同义边，重建等价类并递增词典修订号与摘要指纹。"""
        with self.vault.transaction() as conn:
            if replace_existing:
                conn.execute("DELETE FROM synonym_edges WHERE epoch_id = ?", (epoch_id,))
            for edge in edges:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO synonym_edges (
                        epoch_id, term_a, term_b, lang_a, lang_b, weight, hs_hint
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        epoch_id,
                        edge.term_a.strip(),
                        edge.term_b.strip(),
                        edge.lang_a.strip().lower(),
                        edge.lang_b.strip().lower(),
                        float(edge.weight),
                        edge.hs_hint.strip(),
                    ),
                )
            rows = conn.execute(
                "SELECT term_a, term_b, lang_a, lang_b, weight, hs_hint FROM synonym_edges WHERE epoch_id = ?",
                (epoch_id,),
            ).fetchall()
            all_edges = [
                SynonymEdge(
                    term_a=row["term_a"],
                    term_b=row["term_b"],
                    lang_a=row["lang_a"],
                    lang_b=row["lang_b"],
                    weight=float(row["weight"]),
                    hs_hint=row["hs_hint"],
                )
                for row in rows
            ]
            clusters, glossary_digest = self._merger.merge(all_edges)

            conn.execute("DELETE FROM synset_members WHERE epoch_id = ?", (epoch_id,))
            for cluster in clusters:
                hints_json = json.dumps(list(cluster.hs_hints), ensure_ascii=False)
                for member in cluster.members:
                    conn.execute(
                        """
                        INSERT INTO synset_members (
                            epoch_id, normalized_term, surface_term, lang,
                            synset_id, canonical_term, hs_hints_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            epoch_id,
                            member.normalized_term,
                            member.surface_term,
                            member.lang,
                            cluster.synset_id,
                            cluster.canonical_term,
                            hints_json,
                        ),
                    )

            epoch_row = conn.execute(
                "SELECT glossary_revision FROM tariff_epochs WHERE epoch_id = ?",
                (epoch_id,),
            ).fetchone()
            new_revision = 1
            if epoch_row is not None:
                new_revision = int(epoch_row["glossary_revision"]) + 1
                conn.execute(
                    """
                    UPDATE tariff_epochs
                    SET glossary_revision = ?, glossary_digest = ?, updated_at = ?
                    WHERE epoch_id = ?
                    """,
                    (new_revision, glossary_digest, utc_now_iso(), epoch_id),
                )

        return GlossarySnapshot(
            epoch_id=epoch_id,
            glossary_revision=new_revision,
            glossary_digest=glossary_digest,
            clusters=clusters,
            edge_count=len(all_edges),
        )

    def get_snapshot(self, epoch_id: str) -> GlossarySnapshot:
        """从 SQLite 加载指定纪元的完整等价类词典快照。"""
        epoch_row = self.vault.get_epoch_row(epoch_id)
        revision = int(epoch_row["glossary_revision"]) if epoch_row else 1
        stored_digest = str(epoch_row["glossary_digest"]) if epoch_row else ""
        member_rows = self.vault.query_all(
            "SELECT * FROM synset_members WHERE epoch_id = ? ORDER BY synset_id ASC, normalized_term ASC",
            (epoch_id,),
        )
        edge_row = self.vault.query_one(
            "SELECT COUNT(*) AS cnt FROM synonym_edges WHERE epoch_id = ?",
            (epoch_id,),
        )
        edge_count = int(edge_row["cnt"]) if edge_row else 0
        by_synset: dict[str, dict[str, Any]] = {}
        for row in member_rows:
            sid = row["synset_id"]
            bucket = by_synset.setdefault(
                sid,
                {
                    "canonical_term": row["canonical_term"],
                    "hs_hints": json.loads(row["hs_hints_json"]),
                    "members": [],
                },
            )
            bucket["members"].append(
                SynsetMember(
                    normalized_term=row["normalized_term"],
                    surface_term=row["surface_term"],
                    lang=row["lang"],
                )
            )
        clusters = tuple(
            sorted(
                (
                    SynsetCluster(
                        synset_id=sid,
                        canonical_term=data["canonical_term"],
                        members=tuple(data["members"]),
                        hs_hints=tuple(data["hs_hints"]),
                    )
                    for sid, data in by_synset.items()
                ),
                key=lambda c: (c.canonical_term, c.synset_id),
            )
        )
        return GlossarySnapshot(
            epoch_id=epoch_id,
            glossary_revision=revision,
            glossary_digest=stored_digest,
            clusters=clusters,
            edge_count=edge_count,
        )

    def lookup_term_cluster(self, epoch_id: str, term: str) -> SynsetCluster | None:
        """精确查询给定术语在当前税则纪元所属的同义等价类。"""
        norm = normalize_glossary_term(term)
        row = self.vault.query_one(
            "SELECT synset_id, canonical_term, hs_hints_json FROM synset_members WHERE epoch_id = ? AND normalized_term = ?",
            (epoch_id, norm),
        )
        if row is None:
            return None
        members_rows = self.vault.query_all(
            "SELECT normalized_term, surface_term, lang FROM synset_members WHERE epoch_id = ? AND synset_id = ? ORDER BY normalized_term ASC",
            (epoch_id, row["synset_id"]),
        )
        members = tuple(
            SynsetMember(
                normalized_term=m["normalized_term"],
                surface_term=m["surface_term"],
                lang=m["lang"],
            )
            for m in members_rows
        )
        return SynsetCluster(
            synset_id=row["synset_id"],
            canonical_term=row["canonical_term"],
            members=members,
            hs_hints=tuple(json.loads(row["hs_hints_json"])),
        )

    def match_query_clusters(self, epoch_id: str, normalized_terms: tuple[str, ...]) -> list[tuple[str, SynsetCluster]]:
        """在当前税则纪元词典中匹配单字/短语/复合词命中的全部同义等价类。"""
        snapshot = self.get_snapshot(epoch_id)
        term_index: dict[str, SynsetCluster] = {}
        for cluster in snapshot.clusters:
            for member in cluster.members:
                term_index[member.normalized_term] = cluster

        matches: list[tuple[str, SynsetCluster]] = []
        seen: set[tuple[str, str]] = set()
        n = len(normalized_terms)

        # 支持 1..3-gram 短语匹配以及词元内精确/子串命中
        for i in range(n):
            for width in (3, 2, 1):
                if i + width > n:
                    continue
                phrase = " ".join(normalized_terms[i : i + width])
                joined = "".join(normalized_terms[i : i + width])
                for candidate in (phrase, joined):
                    cluster = term_index.get(candidate)
                    if cluster is not None:
                        key = (candidate, cluster.synset_id)
                        if key not in seen:
                            seen.add(key)
                            matches.append((candidate, cluster))
            # 针对中文长复合品名（如“便携设备用锂电芯”包含“锂电芯”）执行子串词典命中
            single = normalized_terms[i]
            if len(single) >= 3:
                for dict_term, cluster in term_index.items():
                    if len(dict_term) >= 3 and dict_term != single and dict_term in single:
                        key = (dict_term, cluster.synset_id)
                        if key not in seen:
                            seen.add(key)
                            matches.append((dict_term, cluster))
        return matches
