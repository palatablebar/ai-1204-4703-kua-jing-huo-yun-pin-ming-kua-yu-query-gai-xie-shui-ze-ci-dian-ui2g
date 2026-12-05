"""M1 公开数据契约：词元切片、精确原文字符偏移量与切分诊断结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenizationOptions:
    """报关品名切分配置参数。"""

    preserve_combining_marks: bool = True
    normalize_fullwidth: bool = True
    strip_zero_width: bool = True
    max_token_length: int = 64
    emit_cjk_subterms: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "preserve_combining_marks": self.preserve_combining_marks,
            "normalize_fullwidth": self.normalize_fullwidth,
            "strip_zero_width": self.strip_zero_width,
            "max_token_length": self.max_token_length,
            "emit_cjk_subterms": self.emit_cjk_subterms,
        }


@dataclass(frozen=True)
class TokenSpan:
    """单个报关品名词元及其在原始字符串中的精确字符偏移区间 [char_start, char_end)。"""

    token_index: int
    surface: str
    normalized: str
    char_start: int
    char_end: int
    kind: str
    lang: str
    has_combining_mark: bool = False
    had_fullwidth: bool = False

    def verify_against(self, raw_text: str) -> bool:
        """校验 char_start/char_end 是否能够无损回切原始文本。"""
        if self.char_start < 0 or self.char_end > len(raw_text) or self.char_start >= self.char_end:
            return False
        return raw_text[self.char_start : self.char_end] == self.surface

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_index": self.token_index,
            "surface": self.surface,
            "normalized": self.normalized,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "kind": self.kind,
            "lang": self.lang,
            "has_combining_mark": self.has_combining_mark,
            "had_fullwidth": self.had_fullwidth,
        }


@dataclass(frozen=True)
class TokenizationResult:
    """报关品名切分结果，包含精确原文切片、规范化查询串及偏移一致性自检标记。"""

    raw_text: str
    normalized_query: str
    spans: tuple[TokenSpan, ...]
    offsets_verified: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    combining_clusters_preserved: int = 0
    fullwidth_tokens_normalized: int = 0

    @property
    def normalized_terms(self) -> tuple[str, ...]:
        """返回去空后的规范化词元序列。"""
        return tuple(span.normalized for span in self.spans if span.normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "normalized_query": self.normalized_query,
            "spans": [span.to_dict() for span in self.spans],
            "offsets_verified": self.offsets_verified,
            "warnings": list(self.warnings),
            "combining_clusters_preserved": self.combining_clusters_preserved,
            "fullwidth_tokens_normalized": self.fullwidth_tokens_normalized,
        }
