"""双语扩展词图构建与纪元/配置指纹缓存失效校验引擎（TRAP-54）。"""

from __future__ import annotations

import json
import re
from typing import Any

from freight_hs_query.bilingual_expand.contracts import (
    ExpandedTermNode,
    ExpansionConfig,
    ExpansionLattice,
)
from freight_hs_query.core.tariff_vault import TariffVault, compute_digest, utc_now_iso
from freight_hs_query.effective_epoch.contracts import EpochRecord
from freight_hs_query.tariff_glossary.contracts import SynsetCluster
from freight_hs_query.token_offsets.contracts import TokenizationResult

SUBTOKEN_SPLIT_RE = re.compile(r"[\s/_]+")


def compute_config_digest(config: ExpansionConfig) -> str:
    """计算扩展配置的确定性摘要指纹。"""
    return compute_digest(config.to_dict())


def compute_cache_key(
    normalized_query: str,
    epoch_id: str,
    glossary_revision: int,
    glossary_digest: str,
    config_digest: str,
    spec_facts_digest: str = "",
) -> str:
    """组合查询串、纪元编号、词典修订/摘要、配置哈希及结构化规格指纹生成唯一缓存键。"""
    return compute_digest(
        {
            "normalized_query": normalized_query,
            "epoch_id": epoch_id,
            "glossary_revision": glossary_revision,
            "glossary_digest": glossary_digest,
            "config_digest": config_digest,
            # 预填规格参与缓存键：同一品名附带不同预填规格须各自重算，不被旧词图污染
            "spec_facts_digest": spec_facts_digest,
        }
    )


class LatticeExpander:
    """结合词元切分与多语同义等价类构建加权扩展词图，并在 SQLite 缓存层严格校验版本指纹。"""

    def __init__(self, vault: TariffVault) -> None:
        self.vault = vault

    def inspect_or_invalidate_cache(
        self,
        normalized_query: str,
        epoch: EpochRecord,
        config_digest: str,
        spec_facts_digest: str = "",
    ) -> tuple[dict[str, Any] | None, str, int]:
        """校验查询缓存：版本一致则命中，若纪元/词典/配置/预填规格任一指纹漂移则自动作废旧缓存（TRAP-54）。"""
        expected_key = compute_cache_key(
            normalized_query=normalized_query,
            epoch_id=epoch.epoch_id,
            glossary_revision=epoch.glossary_revision,
            glossary_digest=epoch.glossary_digest,
            config_digest=config_digest,
            spec_facts_digest=spec_facts_digest,
        )
        existing_rows = self.vault.query_all(
            "SELECT * FROM expansion_cache WHERE normalized_query = ?",
            (normalized_query,),
        )
        if not existing_rows:
            return None, "MISS", 0

        exact_row: dict[str, Any] | None = None
        stale_keys: list[str] = []
        invalidation_reason = "MISS"

        for row in existing_rows:
            if (
                str(row["cache_key"]) == expected_key
                and str(row["epoch_id"]) == epoch.epoch_id
                and int(row["glossary_revision"]) == epoch.glossary_revision
                and str(row["glossary_digest"]) == epoch.glossary_digest
                and str(row["config_digest"]) == config_digest
            ):
                exact_row = row
            else:
                stale_keys.append(str(row["cache_key"]))
                if str(row["epoch_id"]) != epoch.epoch_id:
                    invalidation_reason = "INVALIDATED_EPOCH_CHANGE"
                elif (
                    int(row["glossary_revision"]) != epoch.glossary_revision
                    or str(row["glossary_digest"]) != epoch.glossary_digest
                ):
                    if invalidation_reason != "INVALIDATED_EPOCH_CHANGE":
                        invalidation_reason = "INVALIDATED_GLOSSARY_CHANGE"
                elif str(row["config_digest"]) != config_digest:
                    if invalidation_reason == "MISS":
                        invalidation_reason = "INVALIDATED_CONFIG_CHANGE"

        if stale_keys:
            with self.vault.transaction() as conn:
                conn.executemany(
                    "DELETE FROM expansion_cache WHERE cache_key = ?",
                    [(key,) for key in stale_keys],
                )

        if exact_row is not None:
            self.vault.execute(
                "UPDATE expansion_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (expected_key,),
            )
            return json.loads(str(exact_row["lattice_json"])), "HIT", len(stale_keys)

        return None, invalidation_reason, len(stale_keys)

    def build_and_store(
        self,
        token_result: TokenizationResult,
        matched_clusters: list[tuple[str, SynsetCluster]],
        epoch: EpochRecord,
        config: ExpansionConfig,
        cache_status: str,
        invalidated_entries: int,
        spec_facts: tuple[Any, ...] = (),
        prefilled_hs_codes: tuple[str, ...] = (),
    ) -> ExpansionLattice:
        """构建双语扩展词图并写入绑定当前纪元与配置指纹的 SQLite 缓存。"""
        config_digest = compute_config_digest(config)
        nodes: list[ExpandedTermNode] = []
        seen_node_keys: set[tuple[str, str]] = set()
        hs_hint_weights: dict[str, float] = {}
        matched_synset_ids: list[str] = []
        # 结构化规格词元（如 3.7V / 15kg）与预填税号不作为普通检索词展开
        excluded_terms = {span.normalized for span in token_result.spans if span.kind in {"spec_unit", "hs_code", "numeric"}}

        # 1. 原始规范化词元入图（跳过规格/税号类词元）
        for span in token_result.spans:
            if not span.normalized or span.normalized in excluded_terms:
                continue
            key = (span.normalized, "original")
            if key not in seen_node_keys:
                seen_node_keys.add(key)
                nodes.append(
                    ExpandedTermNode(
                        term=span.normalized,
                        source_term=span.normalized,
                        lang=span.lang,
                        weight=float(config.exact_term_weight),
                        origin="original",
                        synset_id=None,
                        hs_hints=(),
                    )
                )

        # 2. 按命中的同义等价类展开中英双语与缩写节点
        for trigger_term, cluster in matched_clusters:
            if cluster.synset_id not in matched_synset_ids:
                matched_synset_ids.append(cluster.synset_id)
            trigger_member = next(
                (m for m in cluster.members if m.normalized_term == trigger_term),
                None,
            )
            trigger_lang = trigger_member.lang if trigger_member is not None else "zh"

            for hint in cluster.hs_hints:
                hs_hint_weights[hint] = max(hs_hint_weights.get(hint, 0.0), 1.0)

            added_for_trigger = 0
            for member in cluster.members:
                if added_for_trigger >= config.max_synonyms_per_term:
                    break
                if member.lang == trigger_lang:
                    origin = "synonym_same_lang"
                    weight = float(config.exact_term_weight) * 0.94
                elif member.lang == "abbrev" or trigger_lang == "abbrev":
                    origin = "abbrev_expand"
                    weight = float(config.abbrev_expansion_weight)
                else:
                    origin = "synonym_cross_lang"
                    weight = float(config.cross_lingual_decay)

                key = (member.normalized_term, origin)
                if key not in seen_node_keys:
                    seen_node_keys.add(key)
                    nodes.append(
                        ExpandedTermNode(
                            term=member.normalized_term,
                            source_term=trigger_term,
                            lang=member.lang,
                            weight=weight,
                            origin=origin,
                            synset_id=cluster.synset_id,
                            hs_hints=cluster.hs_hints,
                        )
                    )
                    added_for_trigger += 1

                if config.include_sub_tokens and " " in member.normalized_term:
                    for sub in SUBTOKEN_SPLIT_RE.split(member.normalized_term):
                        sub_clean = sub.strip()
                        if len(sub_clean) < 2:
                            continue
                        sub_key = (sub_clean, "sub_token")
                        if sub_key not in seen_node_keys:
                            seen_node_keys.add(sub_key)
                            nodes.append(
                                ExpandedTermNode(
                                    term=sub_clean,
                                    source_term=member.normalized_term,
                                    lang=member.lang,
                                    weight=round(weight * 0.85, 6),
                                    origin="sub_token",
                                    synset_id=cluster.synset_id,
                                    hs_hints=cluster.hs_hints,
                                )
                            )

        lexical_terms = tuple(sorted({node.term for node in nodes}))
        merged_specs = tuple(spec_facts) if spec_facts else tuple(token_result.spec_facts)
        lattice = ExpansionLattice(
            raw_query=token_result.raw_text,
            normalized_query=token_result.normalized_query,
            epoch_id=epoch.epoch_id,
            epoch_lock_version=epoch.lock_version,
            glossary_revision=epoch.glossary_revision,
            glossary_digest=epoch.glossary_digest,
            config_digest=config_digest,
            cache_status=cache_status,
            invalidated_entries=invalidated_entries,
            nodes=tuple(nodes),
            matched_synsets=tuple(sorted(matched_synset_ids)),
            hs_hint_weights=hs_hint_weights,
            lexical_terms=lexical_terms,
            spec_facts=merged_specs,
            prefilled_hs_codes=tuple(prefilled_hs_codes),
        )

        spec_facts_digest = compute_digest(
            {
                "specs": [
                    {
                        "kind": spec.kind,
                        "normalized_value": round(spec.normalized_value, 9),
                        "normalized_unit": spec.normalized_unit,
                        "source": spec.source,
                    }
                    for spec in merged_specs
                ],
                "prefilled_hs_codes": list(prefilled_hs_codes),
            }
        )
        cache_key = compute_cache_key(
            normalized_query=token_result.normalized_query,
            epoch_id=epoch.epoch_id,
            glossary_revision=epoch.glossary_revision,
            glossary_digest=epoch.glossary_digest,
            config_digest=config_digest,
            spec_facts_digest=spec_facts_digest,
        )
        with self.vault.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO expansion_cache (
                    cache_key, normalized_query, epoch_id, glossary_revision,
                    glossary_digest, config_digest, lattice_json, created_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    cache_key,
                    token_result.normalized_query,
                    epoch.epoch_id,
                    epoch.glossary_revision,
                    epoch.glossary_digest,
                    config_digest,
                    json.dumps(lattice.to_dict(), ensure_ascii=False, sort_keys=True),
                    utc_now_iso(),
                ),
            )
        return lattice

    def purge_stale_for_active(self, active_epoch: EpochRecord, config_digest: str) -> int:
        """批量清理与当前活跃纪元、词典指纹或配置哈希不一致的陈旧缓存。"""
        with self.vault.transaction() as conn:
            cur = conn.execute(
                """
                DELETE FROM expansion_cache
                WHERE epoch_id != ?
                   OR glossary_revision != ?
                   OR glossary_digest != ?
                   OR config_digest != ?
                """,
                (
                    active_epoch.epoch_id,
                    active_epoch.glossary_revision,
                    active_epoch.glossary_digest,
                    config_digest,
                ),
            )
            return int(cur.rowcount)
