"""M4 服务门面：结合活跃税则纪元构建双语扩展词图并管理版本化缓存。"""

from __future__ import annotations

from typing import Any

from freight_hs_query.bilingual_expand.contracts import (
    ExpansionConfig,
    ExpansionLattice,
)
from freight_hs_query.bilingual_expand.lattice_expander import (
    LatticeExpander,
    compute_config_digest,
)
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.contracts import EpochRecord
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.tariff_glossary.service import TariffGlossaryService
from freight_hs_query.token_offsets.contracts import TokenizationResult
from freight_hs_query.token_offsets.service import TokenOffsetService


class BilingualExpandService:
    """绑定当前税则纪元的双语查询扩展与缓存指纹校验服务。"""

    def __init__(
        self,
        vault: TariffVault,
        token_service: TokenOffsetService,
        glossary_service: TariffGlossaryService,
        epoch_service: EffectiveEpochService,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.vault = vault
        self.token_service = token_service
        self.glossary_service = glossary_service
        self.epoch_service = epoch_service
        cfg = (policy or {}).get("expansion", {})
        self.default_config = ExpansionConfig(
            max_synonyms_per_term=int(cfg.get("max_synonyms_per_term", 8)),
            cross_lingual_decay=float(cfg.get("cross_lingual_decay", 0.85)),
            abbrev_expansion_weight=float(cfg.get("abbrev_expansion_weight", 0.90)),
            exact_term_weight=float(cfg.get("exact_term_weight", 1.0)),
            include_sub_tokens=bool(cfg.get("include_sub_tokens", True)),
        )
        self._expander = LatticeExpander(vault)

    def current_config_digest(self, config: ExpansionConfig | None = None) -> str:
        """返回给定扩展配置的摘要指纹。"""
        return compute_config_digest(config or self.default_config)

    def expand_query(
        self,
        raw_query: str,
        config: ExpansionConfig | None = None,
        token_result: TokenizationResult | None = None,
        epoch: EpochRecord | None = None,
    ) -> tuple[TokenizationResult, ExpansionLattice]:
        """执行切分、版本化缓存校验与双语词图扩展。"""
        active_epoch = epoch or self.epoch_service.get_active_epoch()
        effective_cfg = config or self.default_config
        cfg_digest = compute_config_digest(effective_cfg)
        tokens = token_result or self.token_service.tokenize(raw_query)

        cached_payload, cache_status, invalidated_cnt = self._expander.inspect_or_invalidate_cache(
            normalized_query=tokens.normalized_query,
            epoch=active_epoch,
            config_digest=cfg_digest,
        )
        if cached_payload is not None and cache_status == "HIT":
            lattice = ExpansionLattice.from_cached_payload(
                payload=cached_payload,
                raw_query=tokens.raw_text,
                epoch_lock_version=active_epoch.lock_version,
                cache_status="HIT",
                invalidated_entries=invalidated_cnt,
            )
            return tokens, lattice

        matched_clusters = self.glossary_service.match_query_clusters(
            epoch_id=active_epoch.epoch_id,
            normalized_terms=tokens.normalized_terms,
        )
        lattice = self._expander.build_and_store(
            token_result=tokens,
            matched_clusters=matched_clusters,
            epoch=active_epoch,
            config=effective_cfg,
            cache_status=cache_status,
            invalidated_entries=invalidated_cnt,
        )
        return tokens, lattice

    def purge_stale_caches(self, config: ExpansionConfig | None = None) -> int:
        """主动清除全部非当前活跃纪元或非当前配置哈希的陈旧缓存。"""
        active_epoch = self.epoch_service.get_active_epoch()
        cfg_digest = compute_config_digest(config or self.default_config)
        return self._expander.purge_stale_for_active(active_epoch, cfg_digest)

    def cache_stats(self) -> dict[str, Any]:
        """统计 SQLite 扩展缓存表当前条目数与按纪元分布。"""
        rows = self.vault.query_all(
            """
            SELECT epoch_id, config_digest, COUNT(*) AS entries, SUM(hit_count) AS total_hits
            FROM expansion_cache
            GROUP BY epoch_id, config_digest
            ORDER BY epoch_id ASC
            """
        )
        return {
            "total_entries": sum(int(r["entries"]) for r in rows),
            "by_epoch": rows,
        }
