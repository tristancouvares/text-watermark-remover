"""Core boundary whitespace and rewritten-core stitching."""

from watermark_remover.chunking import chunk_text, stitch_cores
from watermark_remover.textutil import restore_outer_whitespace


def test_restore_outer_whitespace():
    original = "  hello world\n\n"
    model = "HELLO WORLD"
    assert restore_outer_whitespace(original, model) == "  HELLO WORLD\n\n"


def test_rewritten_cores_do_not_glue_sentences():
    text = (
        "Sentence zero ends here. Sentence one continues with more text for length. "
        "Sentence two keeps going with additional words. Sentence three finishes strongly.\n\n"
        "Paragraph two starts after a blank line. More content follows for a second core region "
        "with enough characters to force a split under a small chunk size setting for tests."
    )
    chunks = chunk_text(text, chunk_size=120, context_chars=10)
    assert len(chunks) >= 2
    # Simulate model stripping whitespace from each core
    stripped = {c.id: c.core.strip() for c in chunks}
    stitched = stitch_cores(chunks, stripped, restore_whitespace=True)
    # Must not produce classic glue artifact if originals had separators
    assert "here.Sentence" not in stitched
    # Identity-like recovery of paragraph break when present in original edges
    assert stitched.count("\n\n") == text.count("\n\n") or "\n" in stitched


def test_identity_still_exact_with_restore():
    text = "Alpha.\n\n## Heading\n\n- item\n\ncode:\n    x = 1\n"
    chunks = chunk_text(text, chunk_size=40, context_chars=5)
    out = stitch_cores(chunks, {c.id: c.core for c in chunks})
    assert out == text
