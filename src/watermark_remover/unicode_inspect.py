"""Conservative inspection of invisible and unusual Unicode characters.

Inspection is read-only. Sanitization is deliberately separate and preserves
joiners, variation selectors, and bidirectional controls unless the caller
explicitly opts into removing contextual formatting characters.
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass


_HIGH_CONFIDENCE = {
    0x00AD: "soft hyphen",
    0x200B: "zero width space",
    0x2060: "word joiner",
    0xFEFF: "zero width no-break space / BOM",
}
_JOINERS = {0x200C, 0x200D}
_BIDI_CONTROLS = set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)) | {0x061C, 0x200E, 0x200F}
_UNUSUAL_SPACES = {
    0x00A0,
    0x1680,
    *range(0x2000, 0x200B),
    0x202F,
    0x205F,
    0x3000,
}


@dataclass(frozen=True)
class UnicodeFinding:
    index: int
    codepoint: str
    name: str
    category: str
    risk: str
    action: str
    context: str

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


def inspect_unicode(text: str) -> list[UnicodeFinding]:
    """Return noteworthy characters without changing ``text``."""
    findings: list[UnicodeFinding] = []
    for index, char in enumerate(text):
        cp = ord(char)
        category, risk, action = _classification(cp, char)
        if category is None:
            continue
        findings.append(
            UnicodeFinding(
                index=index,
                codepoint=f"U+{cp:04X}",
                name=unicodedata.name(char, "UNNAMED"),
                category=category,
                risk=risk,
                action=action,
                context=_context(text, index),
            )
        )
    return findings


def sanitize_unicode(
    text: str,
    *,
    strip_suspicious: bool = False,
    include_contextual: bool = False,
    normalize_spaces: bool = False,
) -> str:
    """Apply only explicitly requested Unicode changes.

    ``strip_suspicious`` removes high-confidence invisible carriers and tag
    characters. ``include_contextual`` additionally removes joiners, variation
    selectors, and bidi controls; that can alter emoji, scripts, or display
    order and therefore requires a separate opt-in.
    """
    if not (strip_suspicious or include_contextual or normalize_spaces):
        return text

    output: list[str] = []
    for char in text:
        cp = ord(char)
        if strip_suspicious and _is_conservative_removal(cp):
            continue
        if include_contextual and (
            cp in _JOINERS or cp in _BIDI_CONTROLS or _is_variation_selector(cp)
        ):
            continue
        if normalize_spaces and cp in _UNUSUAL_SPACES:
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def _is_conservative_removal(cp: int) -> bool:
    # A tag cancel alone is suspicious, but removing it without the surrounding
    # tag sequence could alter a legitimate emoji tag sequence. Only remove tag
    # characters as a group through the normal character loop when they occur;
    # keeping the whole range here makes that choice explicit and testable.
    return cp in _HIGH_CONFIDENCE or _is_tag(cp)


def _classification(cp: int, char: str) -> tuple[str | None, str, str]:
    if cp in _HIGH_CONFIDENCE or _is_tag(cp):
        return (
            "invisible-carrier",
            "suspicious",
            "removed only by --strip-suspicious",
        )
    if cp in _JOINERS:
        return (
            "joiner",
            "contextual",
            "preserve by default; can be required by emoji or script shaping",
        )
    if _is_variation_selector(cp):
        return (
            "variation-selector",
            "contextual",
            "preserve by default; can select text/emoji glyph variants",
        )
    if cp in _BIDI_CONTROLS:
        return (
            "bidirectional-control",
            "contextual",
            "preserve by default; review display order and source context",
        )
    if cp in _UNUSUAL_SPACES:
        return (
            "unusual-space",
            "review",
            "preserve by default; use --normalize-spaces explicitly",
        )
    if unicodedata.category(char) == "Cf":
        return (
            "format-control",
            "contextual",
            "preserve by default; investigate before removal",
        )
    return None, "", ""


def _is_tag(cp: int) -> bool:
    return 0xE0001 <= cp <= 0xE007F


def _is_variation_selector(cp: int) -> bool:
    return 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF


def _context(text: str, index: int, radius: int = 8) -> str:
    start = max(0, index - radius)
    end = min(len(text), index + radius + 1)
    visible: list[str] = []
    for char in text[start:end]:
        if char in "\r\n\t":
            visible.append({"\r": "\\r", "\n": "\\n", "\t": "\\t"}[char])
        elif unicodedata.category(char) in {"Cf", "Cc"}:
            visible.append(f"<{ord(char):04X}>")
        else:
            visible.append(char)
    return "".join(visible)
