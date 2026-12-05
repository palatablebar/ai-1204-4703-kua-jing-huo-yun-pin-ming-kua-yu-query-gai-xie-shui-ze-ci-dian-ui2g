"""中英混排、全角规格单位与 Unicode 组合字符保序切分引擎（TRAP-45）。"""

from __future__ import annotations

import math
import re
import unicodedata

from freight_hs_query.token_offsets.contracts import (
    SpecFact,
    TokenizationOptions,
    TokenizationResult,
    TokenSpan,
)

ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"})
SPEC_UNITS = frozenset({
    "mm", "cm", "m", "km", "mg", "g", "kg", "t", "ml", "l", "v", "kv",
    "mv", "a", "ma", "mah", "ah", "w", "kw", "mw", "wh", "kwh", "hz",
    "khz", "mhz", "ghz", "inch", "pcs", "pc", "set", "box", "nm", "um",
})
KNOWN_ABBREVS = frozenset({
    "li-ion", "ss304", "ss316", "mcu", "ic", "sfp+", "pet", "pv", "sic",
    "ssb", "dc", "ac", "dc-ac", "pc", "ssd", "arm", "soc", "led", "usb",
    "batt", "abs", "pvc", "pe", "pp", "cnc", "pcb", "pcba", "oem",
})
HS_FRAGMENT_RE = re.compile(r"^\d{4}(?:\.\d{2}(?:\.\d{2})?)?$")
SPEC_PATTERN_RE = re.compile(
    r"^(?:[mM]\d+(?:[*xX×]\d+(?:\.\d+)?(?:mm|cm)?)?|\d+(?:\.\d+)?(?:[a-zA-Z%]+)(?:[*xX×]\d+(?:\.\d+)?[a-zA-Z]*)?)$"
)

# 结构化物理规格数值解析：<数字><单位>，优先取最长单位避免 mA 被拆成 m + a
_SPEC_VALUE_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)(?P<unit>[a-zA-Z%]+)$")
_WEIGHT_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    # 统一归一到克（g）
    "mg": ("g", 0.001),
    "g": ("g", 1.0),
    "kg": ("g", 1000.0),
    "t": ("g", 1_000_000.0),
}
_VOLTAGE_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    # 统一归一到伏（v）
    "mv": ("v", 0.001),
    "v": ("v", 1.0),
    "kv": ("v", 1000.0),
}


def extract_spec_facts(spans: tuple[TokenSpan, ...]) -> tuple[SpecFact, ...]:
    """从已切分词元中结构化抽取重量与电压事实，保留各自原文偏移（不将规格当普通词展开）。"""
    facts: list[SpecFact] = []
    for span in spans:
        match = _SPEC_VALUE_RE.match(span.normalized)
        if match is None:
            continue
        unit = match.group("unit").lower()
        if unit in _WEIGHT_UNIT_FACTORS:
            kind = "weight"
            norm_unit, factor = _WEIGHT_UNIT_FACTORS[unit]
        elif unit in _VOLTAGE_UNIT_FACTORS:
            kind = "voltage"
            norm_unit, factor = _VOLTAGE_UNIT_FACTORS[unit]
        else:
            continue
        value = float(match.group("num"))
        if not math.isfinite(value):
            continue
        facts.append(
            SpecFact(
                kind=kind,
                value=value,
                unit=unit,
                normalized_value=round(value * factor, 9),
                normalized_unit=norm_unit,
                surface=span.surface,
                char_start=span.char_start,
                char_end=span.char_end,
                token_index=span.token_index,
                source="query",
            )
        )
    return tuple(facts)


def spec_fact_from_value(kind: str, value: float, unit: str, source: str = "prefill") -> SpecFact:
    """将报关单预填税号旁附带的结构化规格（如重量/电压）转为带统一物理单位的 SpecFact。"""
    unit = unit.strip().lower()
    if kind == "weight" and unit in _WEIGHT_UNIT_FACTORS:
        norm_unit, factor = _WEIGHT_UNIT_FACTORS[unit]
    elif kind == "voltage" and unit in _VOLTAGE_UNIT_FACTORS:
        norm_unit, factor = _VOLTAGE_UNIT_FACTORS[unit]
    else:
        raise ValueError(f"Unsupported spec kind/unit: {kind}/{unit}")
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite spec value for {kind}: {value}")
    return SpecFact(
        kind=kind,
        value=float(value),
        unit=unit,
        normalized_value=round(float(value) * factor, 9),
        normalized_unit=norm_unit,
        surface=f"{value}{unit}",
        char_start=-1,
        char_end=-1,
        token_index=-1,
        source=source,
    )


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def _is_combining(ch: str) -> bool:
    return unicodedata.combining(ch) > 0 or unicodedata.category(ch) in {"Mn", "Mc", "Me"}


def _is_fullwidth(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) == "F" or (0xFF01 <= ord(ch) <= 0xFF60)


def _fold_char_class(ch: str) -> str:
    """基于原始单字符分类，不改变原串长度与字符索引。"""
    if ch in ZERO_WIDTH_CHARS:
        return "zw"
    if _is_combining(ch):
        return "comb"
    if _is_cjk(ch):
        return "cjk"
    nfkc = unicodedata.normalize("NFKC", ch)
    if len(nfkc) == 1:
        if nfkc.isdigit():
            return "digit"
        if nfkc.isalpha():
            return "latin"
        if nfkc in {"-", "+", ".", "*", "×", "%"}:
            return "joiner"
    elif nfkc and all(c.isalnum() for c in nfkc):
        return "latin"
    return "sep"


def _normalize_surface(surface: str, options: TokenizationOptions) -> tuple[str, bool, bool]:
    """将原文切片规范化为检索词形式，同时记录是否含组合字符或全角字符。"""
    has_combining = any(_is_combining(ch) for ch in surface)
    had_fullwidth = any(_is_fullwidth(ch) for ch in surface)
    cleaned = "".join(
        ch for ch in surface if not (options.strip_zero_width and ch in ZERO_WIDTH_CHARS)
    )
    if options.normalize_fullwidth:
        cleaned = unicodedata.normalize("NFKC", cleaned)
    else:
        cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.replace("×", "*").strip()
    return cleaned.casefold(), has_combining, had_fullwidth


def _classify_token(normalized: str, primary_script: str) -> tuple[str, str]:
    """判定词元业务类别（cjk / abbrev / spec_unit / hs_code / latin / numeric）。"""
    if HS_FRAGMENT_RE.match(normalized):
        return "hs_code", "code"
    if normalized in KNOWN_ABBREVS:
        return "abbrev", "abbrev"
    if primary_script == "cjk":
        return "cjk", "zh"
    if SPEC_PATTERN_RE.match(normalized):
        return "spec_unit", "spec"
    if any(ch.isdigit() for ch in normalized) and any(ch.isalpha() for ch in normalized):
        tail = re.sub(r"^[\d.*+-]+", "", normalized)
        if tail in SPEC_UNITS or re.match(r"^[mM]\d+", normalized):
            return "spec_unit", "spec"
        return "abbrev", "abbrev"
    if normalized.isdigit():
        return "numeric", "spec"
    return "latin", "en"


class SpanTokenizer:
    """在原始 Unicode 索引空间上直接切分中英混排与全角规格品名，确保零偏移漂移。"""

    def __init__(self, options: TokenizationOptions | None = None) -> None:
        self.options = options or TokenizationOptions()

    def _can_join_latin_numeric(
        self, raw_text: str, idx: int, current_kind: str, ch: str
    ) -> bool:
        """判定符号（- / + / . / * / %）是否属于当前英文缩写或规格词内部。"""
        nfkc = unicodedata.normalize("NFKC", ch)
        if nfkc == "+":
            return current_kind in {"latin", "alnum"}
        if nfkc == "%":
            return current_kind in {"digit", "alnum"}
        if nfkc in {"-", ".", "*", "×"}:
            if idx + 1 >= len(raw_text):
                return False
            nxt_cls = _fold_char_class(raw_text[idx + 1])
            return nxt_cls in {"latin", "digit"}
        return False

    def tokenize(self, raw_text: str) -> TokenizationResult:
        """执行原文保序切分并校验每个词元的 char_start/char_end 回切一致性。"""
        if not isinstance(raw_text, str):
            raw_text = str(raw_text)
        n = len(raw_text)
        spans: list[TokenSpan] = []
        warnings: list[str] = []
        combining_preserved = 0
        fullwidth_count = 0

        idx = 0
        while idx < n:
            ch = raw_text[idx]
            cls = _fold_char_class(ch)
            if cls in {"sep", "zw"}:
                idx += 1
                continue
            if cls == "comb":
                warnings.append(f"orphan_combining_mark_at_{idx}")
                idx += 1
                continue

            start = idx
            if cls == "cjk":
                idx += 1
                while idx < n:
                    nxt_cls = _fold_char_class(raw_text[idx])
                    if nxt_cls == "cjk" or (nxt_cls == "comb" and self.options.preserve_combining_marks):
                        idx += 1
                    else:
                        break
                primary = "cjk"
            else:
                mode = "digit" if cls == "digit" else "latin"
                idx += 1
                while idx < n:
                    cur_ch = raw_text[idx]
                    nxt_cls = _fold_char_class(cur_ch)
                    if nxt_cls == "comb" and self.options.preserve_combining_marks:
                        idx += 1
                        continue
                    if nxt_cls in {"latin", "digit"}:
                        if nxt_cls != mode:
                            mode = "alnum"
                        idx += 1
                        continue
                    if nxt_cls == "joiner" and self._can_join_latin_numeric(raw_text, idx, mode, cur_ch):
                        idx += 1
                        continue
                    break
                primary = mode

            end = idx
            if end - start > self.options.max_token_length:
                end = start + self.options.max_token_length
                while end < idx and _is_combining(raw_text[end]):
                    end += 1
                idx = end
                warnings.append(f"truncated_overlong_token_at_{start}")

            surface = raw_text[start:end]
            normalized, has_comb, had_fw = _normalize_surface(surface, self.options)
            if not normalized:
                continue
            if has_comb:
                combining_preserved += 1
            if had_fw:
                fullwidth_count += 1
            kind, lang = _classify_token(normalized, primary)
            spans.append(
                TokenSpan(
                    token_index=len(spans),
                    surface=surface,
                    normalized=normalized,
                    char_start=start,
                    char_end=end,
                    kind=kind,
                    lang=lang,
                    has_combining_mark=has_comb,
                    had_fullwidth=had_fw,
                )
            )

        if not spans:
            warnings.append("empty_or_non_lexical_query")

        verified = all(span.verify_against(raw_text) for span in spans)
        normalized_query = " ".join(span.normalized for span in spans)
        spec_facts = extract_spec_facts(tuple(spans))
        prefilled_hs_codes = tuple(
            sorted({span.normalized for span in spans if span.kind == "hs_code"})
        )
        return TokenizationResult(
            raw_text=raw_text,
            normalized_query=normalized_query,
            spans=tuple(spans),
            offsets_verified=verified,
            warnings=tuple(warnings),
            combining_clusters_preserved=combining_preserved,
            fullwidth_tokens_normalized=fullwidth_count,
            spec_facts=spec_facts,
            prefilled_hs_codes=prefilled_hs_codes,
        )
