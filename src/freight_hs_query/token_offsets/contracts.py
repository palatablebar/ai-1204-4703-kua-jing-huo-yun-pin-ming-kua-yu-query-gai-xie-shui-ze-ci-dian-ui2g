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
class SpecFact:
    """报关品名中结构化抽取出的重量/电压等物理规格事实及其原文偏移。"""

    kind: str
    value: float
    unit: str
    normalized_value: float
    normalized_unit: str
    surface: str
    char_start: int
    char_end: int
    token_index: int
    source: str = "query"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": round(self.value, 6),
            "unit": self.unit,
            "normalized_value": round(self.normalized_value, 6),
            "normalized_unit": self.normalized_unit,
            "surface": self.surface,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_index": self.token_index,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SpecFact":
        return cls(
            kind=str(payload["kind"]),
            value=float(payload["value"]),
            unit=str(payload["unit"]),
            normalized_value=float(payload["normalized_value"]),
            normalized_unit=str(payload["normalized_unit"]),
            surface=str(payload["surface"]),
            char_start=int(payload["char_start"]),
            char_end=int(payload["char_end"]),
            token_index=int(payload["token_index"]),
            source=str(payload.get("source", "query")),
        )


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
    spec_facts: tuple[SpecFact, ...] = field(default_factory=tuple)
    prefilled_hs_codes: tuple[str, ...] = field(default_factory=tuple)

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
            "spec_facts": [fact.to_dict() for fact in self.spec_facts],
            "prefilled_hs_codes": list(self.prefilled_hs_codes),
        }
