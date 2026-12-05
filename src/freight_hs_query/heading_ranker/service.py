"""M5 服务门面：执行纪元绑定 HS 税目融合排序、尺度不变融合接口与稳定 Softmax 工具。"""

from __future__ import annotations

from typing import Any

from freight_hs_query.bilingual_expand.contracts import ExpansionLattice
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.heading_ranker.contracts import RankingConfig, RankingResult
from freight_hs_query.heading_ranker.hybrid_scorer import (
    HybridHeadingScorer,
    stable_logsumexp,
    stable_softmax,
)


class HeadingRankerService:
    """面向双语扩展词图的 HS 税目异构融合打分与排序服务。"""

    def __init__(self, vault: TariffVault, policy: dict[str, Any] | None = None) -> None:
        self.vault = vault
        cfg = (policy or {}).get("ranking", {})
        self.config = RankingConfig(
            bm25_k1=float(cfg.get("bm25_k1", 1.5)),
            bm25_b=float(cfg.get("bm25_b", 0.75)),
            rrf_k=float(cfg.get("rrf_k", 60.0)),
            rrf_weight=float(cfg.get("rrf_weight", 0.60)),
            quantile_weight=float(cfg.get("quantile_weight", 0.40)),
            lexical_channel_weight=float(cfg.get("lexical_channel_weight", 0.52)),
            semantic_channel_weight=float(cfg.get("semantic_channel_weight", 0.48)),
            logit_scale=float(cfg.get("logit_scale", 6.0)),
            top_k=int(cfg.get("top_k", 5)),
            prefill_aligned_boost=float(cfg.get("prefill_aligned_boost", 0.03)),
            prefill_severe_gap=float(cfg.get("prefill_severe_gap", 0.18)),
            physical_demotion_logit_penalty=float(cfg.get("physical_demotion_logit_penalty", 20.0)),
        )
        self._scorer = HybridHeadingScorer(self.config)

    def rank_for_lattice(self, lattice: ExpansionLattice) -> RankingResult:
        """按扩展词图绑定的税则纪元加载 HS 目录并输出融合排序候选单。"""
        headings = self.vault.list_headings_for_epoch(lattice.epoch_id)
        original_terms = tuple(
            node.term for node in lattice.nodes if node.origin == "original"
        )
        return self._scorer.score_headings(
            epoch_id=lattice.epoch_id,
            heading_rows=headings,
            weighted_query_terms=lattice.weighted_terms(),
            hs_hint_weights=lattice.hs_hint_weights,
            original_terms=original_terms,
            spec_facts=lattice.spec_facts,
            prefilled_hs_codes=lattice.prefilled_hs_codes,
        )

    def fuse_channels(
        self,
        lexical_scores: dict[str, float],
        semantic_scores: dict[str, float],
    ) -> list[tuple[str, float]]:
        """直接对异构词法分与语义分执行 RRF/分位数融合并返回降序排序表。"""
        fused = self._scorer.fuse_heterogeneous_channels(lexical_scores, semantic_scores)
        return sorted(
            ((code, detail["fused_score"]) for code, detail in fused.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )

    def normalize_logits(
        self,
        logits: list[float] | tuple[float, ...],
        temperature: float = 1.0,
    ) -> tuple[list[float], float]:
        """返回数值稳定 Softmax 分布与 LogSumExp 值（TRAP-31）。"""
        lse = stable_logsumexp(logits)
        probs = stable_softmax(logits, temperature=temperature)
        return probs, lse
