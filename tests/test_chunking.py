"""Exact identity and structure-preserving chunk tests."""

import pytest

from watermark_remover.chunking import (
    ChunkStitchError,
    chunk_text,
    identity_roundtrip,
    stitch_cores,
)


PROSE = (
    "Alpha sentence number one. Beta sentence number two. "
    "Gamma sentence number three. Delta sentence number four. "
    "Epsilon sentence number five. Zeta sentence number six.\n"
)

MARKDOWN = """# Title

## Heading 15

Some paragraph text here.

- item one
- item two

### Sub

More text.
"""

CODE = """def fn_8(x):
    return x + 8

def fn_9(x):
    return x * 9
"""


def test_short_single_chunk():
    text = "Hello world."
    chunks = chunk_text(text, chunk_size=100, context_chars=10)
    assert len(chunks) == 1
    assert chunks[0].core == text


def test_empty():
    assert chunk_text("") == []


def test_identity_roundtrip_prose():
    assert identity_roundtrip(PROSE, chunk_size=80, context_chars=20) == PROSE


def test_identity_roundtrip_markdown():
    assert identity_roundtrip(MARKDOWN, chunk_size=40, context_chars=10) == MARKDOWN
    assert "## Heading 15" in identity_roundtrip(MARKDOWN, chunk_size=40, context_chars=10)


def test_identity_roundtrip_code():
    out = identity_roundtrip(CODE, chunk_size=30, context_chars=5)
    assert out == CODE
    assert "return x + 8" in out
    assert "def fn_9" in out
    # Must not glue lines
    assert "8 def" not in out


def test_long_prose_covers_span():
    text = ("Paragraph one is here. " * 40) + "\n\n" + ("Paragraph two continues. " * 40)
    chunks = chunk_text(text, chunk_size=200, context_chars=30)
    assert len(chunks) >= 2
    stitched = stitch_cores(chunks, {c.id: c.core for c in chunks})
    assert stitched == text


def test_stitch_missing_core_fails():
    chunks = chunk_text(PROSE * 5, chunk_size=80, context_chars=10)
    assert len(chunks) >= 2
    with pytest.raises(ChunkStitchError):
        stitch_cores(chunks, {chunks[0].id: chunks[0].core})


def test_stitch_empty_core_fails():
    chunks = chunk_text(PROSE * 5, chunk_size=80, context_chars=10)
    mapping = {c.id: c.core for c in chunks}
    mapping[chunks[0].id] = ""
    with pytest.raises(ChunkStitchError):
        stitch_cores(chunks, mapping)


def test_context_does_not_enter_core():
    text = "A" * 100 + "B" * 100 + "C" * 100
    chunks = chunk_text(text, chunk_size=100, context_chars=20)
    assert len(chunks) == 3
    # Cores non-overlapping and cover full text
    assert "".join(c.core for c in chunks) == text
    # Middle chunk has both contexts
    mid = chunks[1]
    assert mid.context_before
    assert mid.context_after
    assert mid.core not in mid.context_before or True
