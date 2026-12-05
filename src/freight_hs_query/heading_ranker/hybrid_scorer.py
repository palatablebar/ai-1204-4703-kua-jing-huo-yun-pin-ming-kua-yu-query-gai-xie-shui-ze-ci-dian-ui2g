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


def _optional_number(value: Any) -> float | None:
    """将税目行中的可缺省物理上限转换为 float，空值返回 None。"""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _term_in_tf(term: str, tf_map: dict[str, int]) -> bool:
    """判定查询词是否命中税目词表（含长度≥3的包含式匹配）。"""
    if term in tf_map:
        return True
    if len(term) >= 3:
        return any(
            len(doc_t) >= 3 and (doc_t in term or term in doc_t)
            for doc_t in tf_map
        )
    return False


def name_relevance_ratio(code: str, doc_tf: dict[str, dict[str, int]], original_terms: tuple[str, ...]) -> float:
    """计算税目名称与查询品名主词（不含规格/税号）的匹配覆盖率，作为品名主判相关性。"""
    meaningful = [t for t in original_terms if len(t) >= 2]
    if not meaningful:
        return 0.0
    tf_map = doc_tf[code]
    hit = sum(1 for term in meaningful if _term_in_tf(term, tf_map))
    return hit / len(meaningful)


def compute_physical_violations(
    spec_facts: tuple[Any, ...],
    max_weight_kg: float | None,
    max_voltage_v: float | None,
) -> tuple[str, ...]:
    """核对结构化规格是否超出税目物理容量上限，返回违规原因码（如重量/电压超限）。"""
    violations: list[str] = []
    for fact in spec_facts:
        kind = fact.kind
        value = float(fact.normalized_value)
        if kind == "weight" and max_weight_kg is not None:
            # normalized_value 以克计，税目上限以千克计
            if value / 1000.0 > float(max_weight_kg) + 1e-9:
                violations.append(
                    f"WEIGHT_EXCEEDS_HEADING_LIMIT:{value / 1000.0:.6g}kg>{float(max_weight_kg):.6g}kg"
                )
        elif kind == "voltage" and max_voltage_v is not None:
            if value > float(max_voltage_v) + 1e-9:
                violations.append(
                    f"VOLTAGE_EXCEEDS_HEADING_LIMIT:{value:.6g}v>{float(max_voltage_v):.6g}v"
                )
    return tuple(violations)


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
        spec_facts: tuple[Any, ...] = (),
        prefilled_hs_codes: tuple[str, ...] = (),
    ) -> RankingResult:
        """对指定纪元的全部 HS 税目计算 BM25、双语语义余弦相似度、RRF/分位数融合分与稳定后验分布。

        在融合打分之外，额外执行两段安全约束：
        - 物理上限：若查询重量/电压超出某税目容量上限，该候选降级并失去高置信排位资格；
        - 预填税号防护：预填税号仅作加性提速信号，须与品名主判核对，严重背离时不自动放行。
        """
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
                prefilled_hs_codes=tuple(prefilled_hs_codes),
                prefill_alignment="ABSENT" if not prefilled_hs_codes else "UNMATCHED",
                spec_facts=tuple(
                    fact.to_dict() if hasattr(fact, "to_dict") else dict(fact) for fact in spec_facts
                ),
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
        row_by_code = {str(row["hs_code"]): row for row in heading_rows}
        all_codes = [str(row["hs_code"]) for row in heading_rows]

        # 3a. 结构化规格的物理上限核对：超限候选降级并失去高置信排位资格
        phys_violations: dict[str, tuple[str, ...]] = {}
        for code in all_codes:
            row = row_by_code[code]
            phys_violations[code] = compute_physical_violations(
                spec_facts,
                _optional_number(row.get("max_weight_kg")),
                _optional_number(row.get("max_voltage_v")),
            )

        # 3b. 预填税号与品名主判对齐核验：量级越界或名称严重背离则阻断自动放行
        prefill_eval = self._evaluate_prefill(
            prefilled_hs_codes=prefilled_hs_codes,
            all_codes=all_codes,
            doc_tf=doc_tf,
            original_terms=original_terms,
            semantic_scores=semantic_scores,
            phys_violations=phys_violations,
            fused_details=fused_details,
        )
        code_prefill_role: dict[str, str] = prefill_eval["roles"]

        # 3c. 计算每个候选的最终融合分（预填对齐加性提速）、降级后 logit 与排序
        final_fused: dict[str, float] = {}
        final_logit: dict[str, float] = {}
        demotion_reasons: dict[str, tuple[str, ...]] = {}
        eligible: dict[str, bool] = {}
        penalty = float(self.config.physical_demotion_logit_penalty)
        top_before_logit = max(fused_details[c]["fused_logit"] for c in all_codes)
        for code in all_codes:
            base_fused = fused_details[code]["fused_score"]
            boost = 0.0
            if code_prefill_role.get(code) == "ALIGNED":
                boost = float(self.config.prefill_aligned_boost)
            fused_score = min(1.0, base_fused + boost)
            roles = []
            if boost > 0.0:
                roles.append("PREFILL_ALIGNED_BOOST")
            if phys_violations[code]:
                roles.extend(phys_violations[code])
            demotion_reasons[code] = tuple(roles)
            is_eligible = not phys_violations[code]
            eligible[code] = is_eligible
            logit = fused_score * float(self.config.logit_scale)
            if not is_eligible:
                # 降级：将 logit 压到远低于最高候选，排除高置信排位并压缩后验概率
                logit = min(logit, top_before_logit - penalty)
            final_fused[code] = fused_score
            final_logit[code] = logit

        ordered_codes = sorted(
            all_codes,
            key=lambda c: (
                0 if eligible[c] else 1,
                -final_fused[c],
                -bm25_scores[c],
                -semantic_scores[c],
                c,
            ),
        )
        all_logits = [final_logit[c] for c in ordered_codes]
        lse_val = stable_logsumexp(all_logits)
        probs = stable_softmax(all_logits, temperature=1.0)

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
                    fused_score=final_fused[code],
                    fused_logit=final_logit[code],
                    raw_probability=probs[idx - 1],
                    matched_terms=tuple(matched_terms_by_code[code]),
                    max_weight_kg=_optional_number(row.get("max_weight_kg")),
                    max_voltage_v=_optional_number(row.get("max_voltage_v")),
                    physical_violations=phys_violations[code],
                    eligible_for_high_confidence=eligible[code],
                    demotion_reasons=demotion_reasons[code],
                    prefill_role=code_prefill_role.get(code, "none"),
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
            prefilled_hs_codes=tuple(prefilled_hs_codes),
            prefill_alignment=prefill_eval["alignment"],
            prefill_name_relevance=prefill_eval["prefill_relevance"],
            top_candidate_name_relevance=prefill_eval["top_relevance"],
            prefill_semantic_cosine=prefill_eval["prefill_cosine"],
            prefill_severe=prefill_eval["severe"],
            spec_facts=tuple(
                fact.to_dict() if hasattr(fact, "to_dict") else dict(fact) for fact in spec_facts
            ),
            physical_disqualifications=tuple(
                f"{code}:{reason}" for code in all_codes for reason in phys_violations[code]
            ),
        )

    def _evaluate_prefill(
        self,
        prefilled_hs_codes: tuple[str, ...],
        all_codes: list[str],
        doc_tf: dict[str, dict[str, int]],
        original_terms: tuple[str, ...],
        semantic_scores: dict[str, float],
        phys_violations: dict[str, tuple[str, ...]],
        fused_details: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        """核验预填税号与品名主判一致性，并判定其与最终 Top 候选的对齐关系。"""
        result: dict[str, Any] = {
            "alignment": "ABSENT",
            "roles": {},
            "prefill_relevance": None,
            "top_relevance": None,
            "prefill_cosine": None,
            "severe": False,
        }
        if not prefilled_hs_codes:
            return result

        code_set = {c for c in all_codes}
        known = [c for c in prefilled_hs_codes if c in code_set]
        unknown = [c for c in prefilled_hs_codes if c not in code_set]

        prefill_relevance = max(
            (name_relevance_ratio(c, doc_tf, original_terms) for c in known), default=0.0
        )
        prefill_cosine = max((float(semantic_scores.get(c, 0.0)) for c in known), default=0.0)

        # 品名主判：按融合分（未含预填提速与物理降级）确定的名词面最高税目；
        # 物理越限是独立维度，不得抹去品名证据，故此处不排除物理越限候选
        top_nominal = max(
            all_codes, key=lambda c: (fused_details[c]["fused_score"], -len(c), c)
        )
        top_relevance = name_relevance_ratio(top_nominal, doc_tf, original_terms)

        roles: dict[str, str] = {}
        severe = False
        if not known:
            result.update(
                alignment="UNMATCHED",
                roles=roles,
                prefill_relevance=0.0,
                top_relevance=top_relevance,
                prefill_cosine=0.0,
                severe=True,
            )
            return result

        gap = top_relevance - prefill_relevance
        if gap > float(self.config.prefill_severe_gap) and prefill_relevance < top_relevance:
            severe = True

        for code in known:
            if phys_violations.get(code):
                roles[code] = "PHYSICAL_DISQUALIFIED"
            elif severe:
                roles[code] = "SEVERE_DISAGREE"
            elif prefill_relevance >= top_relevance - 1e-9 or code == top_nominal:
                roles[code] = "ALIGNED"
            else:
                roles[code] = "WEAK_DISAGREE"
        for code in unknown:
            roles[code] = "UNMATCHED"

        if severe:
            alignment = "SEVERE_DISAGREE"
        elif any(r == "ALIGNED" for r in roles.values()):
            alignment = "ALIGNED"
        else:
            alignment = "WEAK_DISAGREE"

        result.update(
            alignment=alignment,
            roles=roles,
            prefill_relevance=round(prefill_relevance, 6),
            top_relevance=round(top_relevance, 6),
            prefill_cosine=round(prefill_cosine, 6),
            severe=severe,
        )
        return result
