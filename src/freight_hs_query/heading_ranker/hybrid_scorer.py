"""异构通道 RRF/分位数校准融合与数值稳定 LogSumExp/Softmax 引擎（TRAP-31 / TRAP-50）。"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from freight_hs_query.heading_ranker.contracts import (
    HeadingCandidate,
    RankingConfig,
    RankingResult,
)

TERM_SPLIT_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff+\-\.%]+")


def stable_logsumexp(logits: list[float] | tuple[float, ...]) -> float:
    """数值稳定 LogSumExp，避免大数值溢出与极小值下溢（TRAP-31）。"""
    if not logits:
        return float("-inf")
    for val in logits:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit encountered: {val}")
    max_val = max(logits)
    acc = sum(math.exp(val - max_val) for val in logits)
    return max_val + math.log(acc)


def stable_softmax(
    logits: list[float] | tuple[float, ...],
    temperature: float = 1.0,
) -> list[float]:
    """基于 LogSumExp 的数值稳定 Softmax 归一化，保证概率和严格逼近 1.0（TRAP-31）。"""
    if not logits:
        return []
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and positive, got {temperature}")
    scaled = [float(val) / float(temperature) for val in logits]
    lse = stable_logsumexp(scaled)
    probs = [math.exp(val - lse) for val in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(probs)
        return [uniform for _ in probs]
    return [p / total for p in probs]


def compute_midranks_descending(scores: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """计算降序并列平均名次（1-based）及经验分位值 [0, 1]，严格满足正缩放不变性（TRAP-50）。"""
    if not scores:
        return {}, {}
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    n = len(ordered)
    ranks: dict[str, float] = {}
    quantiles: dict[str, float] = {}

    # 将相对误差 1e-12 以内的得分视作并列，保证乘以正常数后并列分组完全一致
    max_abs = max(abs(v) for v in scores.values())
    tol = max(1e-12, max_abs * 1e-12)

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(ordered[j][1] - ordered[i][1]) <= tol:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        q_val = 1.0 if n == 1 else (n - avg_rank) / (n - 1)
        for k in range(i, j):
            key = ordered[k][0]
            ranks[key] = avg_rank
            quantiles[key] = q_val
        i = j
    return ranks, quantiles


def _extract_heading_terms(heading_row: dict[str, Any]) -> list[str]:
    keywords = json.loads(str(heading_row["keywords_json"]))
    tokens: list[str] = []
    for kw in keywords:
        cleaned = str(kw).strip().casefold()
        if cleaned:
            tokens.append(cleaned)
            for sub in TERM_SPLIT_RE.split(cleaned):
                if len(sub) >= 2 and sub != cleaned:
                    tokens.append(sub)
    for title_field in ("title_zh", "title_en"):
        raw_title = str(heading_row.get(title_field, "")).casefold()
        for sub in TERM_SPLIT_RE.split(raw_title):
            if len(sub) >= 2:
                tokens.append(sub)
    return tokens


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class HybridHeadingScorer:
    """结合 BM25 词法通道与双语语义向量通道，执行尺度不变的 RRF/分位数融合与稳定归一化。"""

    def __init__(self, config: RankingConfig | None = None) -> None:
        self.config = config or RankingConfig()

    def fuse_heterogeneous_channels(
        self,
        lexical_scores: dict[str, float],
        semantic_scores: dict[str, float],
    ) -> dict[str, dict[str, float]]:
        """对异构尺度的词法分与语义分执行 RRF + 分位数校准融合（TRAP-50）。"""
        keys = sorted(set(lexical_scores) | set(semantic_scores))
        if not keys:
            return {}
        lex_map = {k: float(lexical_scores.get(k, 0.0)) for k in keys}
        sem_map = {k: float(semantic_scores.get(k, 0.0)) for k in keys}

        lex_max = max(lex_map.values())
        sem_max = max(sem_map.values())
        lex_active = lex_max > 1e-15
        sem_active = sem_max > 1e-15

        lex_ranks, lex_quantiles = compute_midranks_descending(lex_map)
        sem_ranks, sem_quantiles = compute_midranks_descending(sem_map)

        rrf_k = float(self.config.rrf_k)
        rrf_scale = rrf_k + 1.0
        w_rrf = float(self.config.rrf_weight)
        w_q = float(self.config.quantile_weight)
        w_lex = float(self.config.lexical_channel_weight)
        w_sem = float(self.config.semantic_channel_weight)

        fused_out: dict[str, dict[str, float]] = {}
        for k in keys:
            if lex_active and lex_map[k] > 0.0:
                lex_rrf_norm = rrf_scale / (rrf_k + lex_ranks[k])
                lex_rel = max(0.0, lex_map[k] / lex_max)
                # 结合 RRF、经验分位数与尺度无关相对幅值比（乘正常数 c>0 严格不变）
                lex_component = (w_rrf * lex_rrf_norm + w_q * lex_quantiles[k]) * (0.35 + 0.65 * lex_rel)
            else:
                lex_component = 0.0

            if sem_active and sem_map[k] > 0.0:
                sem_rrf_norm = rrf_scale / (rrf_k + sem_ranks[k])
                sem_rel = max(0.0, sem_map[k] / sem_max)
                sem_component = (w_rrf * sem_rrf_norm + w_q * sem_quantiles[k]) * (0.35 + 0.65 * sem_rel)
            else:
                sem_component = 0.0

            fused = w_lex * lex_component + w_sem * sem_component
            fused_out[k] = {
                "lexical_rank": lex_ranks[k],
                "semantic_rank": sem_ranks[k],
                "lexical_quantile": lex_quantiles[k] if lex_active else 0.0,
                "semantic_quantile": sem_quantiles[k] if sem_active else 0.0,
                "fused_score": fused,
                "fused_logit": fused * float(self.config.logit_scale),
            }
        return fused_out

    def score_headings(
        self,
        epoch_id: str,
        heading_rows: list[dict[str, Any]],
        weighted_query_terms: dict[str, float],
        hs_hint_weights: dict[str, float],
        original_terms: tuple[str, ...],
    ) -> RankingResult:
        """对指定纪元的全部 HS 税目计算 BM25、双语语义余弦相似度、RRF/分位数融合分与稳定后验分布。"""
        if not heading_rows:
            return RankingResult(
                epoch_id=epoch_id,
                total_headings_evaluated=0,
                lexical_coverage=0.0,
                max_bm25_score=0.0,
                max_semantic_cosine=0.0,
                logsumexp_value=float("-inf"),
                candidates=(),
                all_logits=(),
            )

        doc_terms: dict[str, list[str]] = {}
        doc_tf: dict[str, dict[str, int]] = {}
        doc_vectors: dict[str, list[float]] = {}
        df: dict[str, int] = {}

        for row in heading_rows:
            code = str(row["hs_code"])
            terms = _extract_heading_terms(row)
            doc_terms[code] = terms
            tf_map: dict[str, int] = {}
            for t in terms:
                tf_map[t] = tf_map.get(t, 0) + 1
            doc_tf[code] = tf_map
            for uniq_t in tf_map:
                df[uniq_t] = df.get(uniq_t, 0) + 1
            doc_vectors[code] = [float(x) for x in json.loads(str(row["vector_json"]))]

        num_docs = len(heading_rows)
        avgdl = sum(len(t) for t in doc_terms.values()) / max(num_docs, 1)
        k1 = float(self.config.bm25_k1)
        b = float(self.config.bm25_b)

        # 1. BM25 词法打分 + 词典 HS 提示增量
        bm25_scores: dict[str, float] = {}
        matched_terms_by_code: dict[str, list[str]] = {}
        matched_original_terms: set[str] = set()

        for row in heading_rows:
            code = str(row["hs_code"])
            tf_map = doc_tf[code]
            dl = max(len(doc_terms[code]), 1)
            score = 0.0
            hits: list[str] = []

            for q_term, q_weight in weighted_query_terms.items():
                freq = tf_map.get(q_term, 0)
                if freq == 0 and len(q_term) >= 3:
                    for doc_t, d_freq in tf_map.items():
                        if len(doc_t) >= 3 and (doc_t in q_term or q_term in doc_t):
                            freq = max(freq, d_freq)
                            break
                if freq > 0:
                    doc_freq = df.get(q_term, 1)
                    idf = math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                    denom = freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
                    score += q_weight * idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))
                    hits.append(q_term)
                    if q_term in original_terms:
                        matched_original_terms.add(q_term)

            if code in hs_hint_weights and hs_hint_weights[code] > 0.0:
                score += 4.5 * float(hs_hint_weights[code])
                hits.append(f"hs_hint:{code}")

            bm25_scores[code] = score
            matched_terms_by_code[code] = sorted(set(hits))

        # 2. 从纪元词表投影构建查询语义向量并计算余弦相似度
        vec_dim = len(next(iter(doc_vectors.values()))) if doc_vectors else 0
        query_vec = [0.0] * vec_dim
        term_weight_sum = 0.0
        for q_term, q_weight in weighted_query_terms.items():
            matching_codes = [
                code
                for code, tf_map in doc_tf.items()
                if q_term in tf_map
                or (len(q_term) >= 3 and any(len(dt) >= 3 and (dt in q_term or q_term in dt) for dt in tf_map))
            ]
            if not matching_codes:
                continue
            idf_factor = math.log(1.0 + (num_docs + 0.5) / (len(matching_codes) + 0.5))
            contrib_weight = q_weight * idf_factor / len(matching_codes)
            for code in matching_codes:
                hvec = doc_vectors[code]
                for dim_i in range(vec_dim):
                    query_vec[dim_i] += contrib_weight * hvec[dim_i]
            term_weight_sum += q_weight * idf_factor

        semantic_scores: dict[str, float] = {}
        for row in heading_rows:
            code = str(row["hs_code"])
            if term_weight_sum <= 1e-12:
                semantic_scores[code] = 0.0
            else:
                semantic_scores[code] = max(0.0, _cosine_similarity(query_vec, doc_vectors[code]))

        # 3. 异构 RRF + 分位数校准融合与数值稳定归一化
        fused_details = self.fuse_heterogeneous_channels(bm25_scores, semantic_scores)
        ordered_codes = sorted(
            [str(row["hs_code"]) for row in heading_rows],
            key=lambda c: (-fused_details[c]["fused_score"], -bm25_scores[c], -semantic_scores[c], c),
        )
        all_logits = [fused_details[c]["fused_logit"] for c in ordered_codes]
        lse_val = stable_logsumexp(all_logits)
        probs = stable_softmax(all_logits, temperature=1.0)
        row_by_code = {str(row["hs_code"]): row for row in heading_rows}

        candidates: list[HeadingCandidate] = []
        top_limit = max(1, int(self.config.top_k))
        for idx, code in enumerate(ordered_codes[:top_limit], start=1):
            row = row_by_code[code]
            detail = fused_details[code]
            candidates.append(
                HeadingCandidate(
                    rank=idx,
                    hs_code=code,
                    title_zh=str(row["title_zh"]),
                    title_en=str(row["title_en"]),
                    duty_rate=float(row["duty_rate"]),
                    bm25_score=bm25_scores[code],
                    semantic_cosine=semantic_scores[code],
                    lexical_rank=detail["lexical_rank"],
                    semantic_rank=detail["semantic_rank"],
                    lexical_quantile=detail["lexical_quantile"],
                    semantic_quantile=detail["semantic_quantile"],
                    fused_score=detail["fused_score"],
                    fused_logit=detail["fused_logit"],
                    raw_probability=probs[idx - 1],
                    matched_terms=tuple(matched_terms_by_code[code]),
                )
            )

        meaningful_orig = [t for t in original_terms if len(t) >= 2]
        if meaningful_orig:
            cov = len(matched_original_terms) / len(set(meaningful_orig))
            if hs_hint_weights:
                cov = max(cov, 0.5)
        else:
            cov = 0.0

        return RankingResult(
            epoch_id=epoch_id,
            total_headings_evaluated=num_docs,
            lexical_coverage=min(1.0, cov),
            max_bm25_score=max(bm25_scores.values()) if bm25_scores else 0.0,
            max_semantic_cosine=max(semantic_scores.values()) if semantic_scores else 0.0,
            logsumexp_value=lse_val,
            candidates=tuple(candidates),
            all_logits=tuple(all_logits),
        )
