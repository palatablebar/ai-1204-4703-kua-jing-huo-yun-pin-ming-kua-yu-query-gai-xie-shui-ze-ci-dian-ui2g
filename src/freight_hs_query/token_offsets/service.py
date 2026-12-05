"""M1 服务门面：提供报关品名切分、偏移回切审计与高亮切片提取。"""

from __future__ import annotations

from typing import Any

from freight_hs_query.token_offsets.contracts import (
    TokenizationOptions,
    TokenizationResult,
    TokenSpan,
)
from freight_hs_query.token_offsets.span_tokenizer import SpanTokenizer


class TokenOffsetService:
    """报关品名混合切分与字符 Offset 验证服务。"""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("tokenizer", {})
        self.options = TokenizationOptions(
            preserve_combining_marks=bool(cfg.get("preserve_combining_marks", True)),
            normalize_fullwidth=bool(cfg.get("normalize_fullwidth", True)),
            strip_zero_width=bool(cfg.get("strip_zero_width", True)),
            max_token_length=int(cfg.get("max_token_length", 64)),
        )
        self._engine = SpanTokenizer(self.options)

    def tokenize(self, raw_text: str) -> TokenizationResult:
        """切分原始报关品名字符串并返回带精确原文 Offset 的结果对象。"""
        return self._engine.tokenize(raw_text)

    def verify_spans(self, raw_text: str, spans: tuple[TokenSpan, ...] | list[TokenSpan]) -> dict[str, Any]:
        """逐一验证词元偏移量能否无损回切原始字符串，返回审计明细。"""
        mismatches: list[dict[str, Any]] = []
        for span in spans:
            sliced = raw_text[span.char_start : span.char_end] if 0 <= span.char_start <= span.char_end <= len(raw_text) else ""
            if sliced != span.surface:
                mismatches.append(
                    {
                        "token_index": span.token_index,
                        "expected_surface": span.surface,
                        "actual_slice": sliced,
                        "char_start": span.char_start,
                        "char_end": span.char_end,
                    }
                )
        return {
            "total_spans": len(spans),
            "all_exact": len(mismatches) == 0,
            "mismatches": mismatches,
        }

    def extract_term_slices(self, raw_text: str, target_normalized: set[str]) -> list[dict[str, Any]]:
        """按规范化词元集合反查原始文本中的精确字符高亮位置。"""
        result = self.tokenize(raw_text)
        hits: list[dict[str, Any]] = []
        for span in result.spans:
            if span.normalized in target_normalized:
                hits.append(
                    {
                        "normalized": span.normalized,
                        "surface": raw_text[span.char_start : span.char_end],
                        "char_start": span.char_start,
                        "char_end": span.char_end,
                        "kind": span.kind,
                    }
                )
        return hits
