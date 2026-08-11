"""Non-overlapping core chunking with read-only neighbor context.

Each chunk owns a contiguous core span. Neighbors are supplied to the model
as context only. Stitching concatenates cores in order — never proportional
prefix deletion of rewritten text.

Rewritten cores should already have outer whitespace restored via
:func:`~watermark_remover.textutil.restore_outer_whitespace` before stitching.
"""

from __future__ import annotations

from dataclasses import dataclass

from .textutil import restore_outer_whitespace, tokenize_words


@dataclass(frozen=True)
class Chunk:
    id: str
    index: int
    start: int
    end: int
    core: str
    context_before: str
    context_after: str

    @property
    def token_count(self) -> int:
        return max(1, len(tokenize_words(self.core)))


class ChunkStitchError(ValueError):
    """Fail-closed stitch failures (missing / empty cores)."""


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1800,
    context_chars: int = 200,
) -> list[Chunk]:
    """Split into non-overlapping cores with optional neighbor context."""
    if not text:
        return []
    if chunk_size < 20:
        raise ValueError("chunk_size must be >= 20")
    if context_chars < 0:
        raise ValueError("context_chars must be >= 0")

    if len(text) <= chunk_size:
        return [
            Chunk(
                id="chunk-0",
                index=0,
                start=0,
                end=len(text),
                core=text,
                context_before="",
                context_after="",
            )
        ]

    chunks: list[Chunk] = []
    n = len(text)
    start = 0
    index = 0

    while start < n:
        ideal_end = min(start + chunk_size, n)
        if ideal_end >= n:
            end = n
        else:
            end = _find_break(text, start, ideal_end, chunk_size)
        if end <= start:
            end = min(start + chunk_size, n)

        core = text[start:end]
        before = text[max(0, start - context_chars) : start]
        after = text[end : min(n, end + context_chars)]
        chunks.append(
            Chunk(
                id=f"chunk-{index}",
                index=index,
                start=start,
                end=end,
                core=core,
                context_before=before,
                context_after=after,
            )
        )
        index += 1
        start = end

    return chunks


def _find_break(text: str, start: int, ideal_end: int, chunk_size: int) -> int:
    search_from = start + max(1, int(chunk_size * 0.65))
    if search_from >= ideal_end:
        return ideal_end
    window = text[search_from:ideal_end]

    para = window.rfind("\n\n")
    if para != -1:
        return search_from + para + 2

    nl = window.rfind("\n")
    if nl != -1 and nl > len(window) // 5:
        return search_from + nl + 1

    for sep in (". ", "? ", "! ", "; "):
        pos = window.rfind(sep)
        if pos != -1 and pos > len(window) // 6:
            return search_from + pos + len(sep)

    space = window.rfind(" ")
    if space != -1 and space > len(window) // 4:
        return search_from + space + 1

    return ideal_end


def stitch_cores(
    chunks: list[Chunk],
    rewritten_cores: dict[str, str] | list[str],
    *,
    restore_whitespace: bool = True,
) -> str:
    """Concatenate rewritten cores by stable chunk id / order.

    When ``restore_whitespace`` is True, each rewritten core is passed through
    :func:`restore_outer_whitespace` against the original core so model stripping
    cannot glue ``here.Sentence`` across chunk boundaries.
    """
    if not chunks:
        return ""

    if isinstance(rewritten_cores, list):
        if len(rewritten_cores) != len(chunks):
            raise ChunkStitchError(
                f"expected {len(chunks)} cores, got {len(rewritten_cores)}"
            )
        mapping = {c.id: rewritten_cores[i] for i, c in enumerate(chunks)}
    else:
        mapping = rewritten_cores

    parts: list[str] = []
    seen: set[str] = set()
    for c in chunks:
        if c.id in seen:
            raise ChunkStitchError(f"duplicate chunk id {c.id}")
        seen.add(c.id)
        if c.id not in mapping:
            raise ChunkStitchError(f"missing rewritten core for {c.id}")
        core = mapping[c.id]
        if core is None:
            raise ChunkStitchError(f"missing rewritten core for {c.id}")
        core_s = str(core)
        if not core_s and c.core.strip():
            raise ChunkStitchError(f"empty rewritten core for {c.id}")
        if restore_whitespace:
            core_s = restore_outer_whitespace(c.core, core_s if core_s else c.core)
        parts.append(core_s)

    return "".join(parts)


def identity_roundtrip(text: str, *, chunk_size: int = 1800, context_chars: int = 200) -> str:
    """Chunk then stitch with original cores — must equal ``text`` exactly."""
    chunks = chunk_text(text, chunk_size=chunk_size, context_chars=context_chars)
    return stitch_cores(chunks, {c.id: c.core for c in chunks}, restore_whitespace=True)
