"""Character-offset span kernel and paper-mode transition gates."""

import random

import pytest

from watermark_remover import PipelineMode, RemoverConfig, WatermarkRemover
from watermark_remover.client import LLMClient
from watermark_remover.oracles.perturbation import PerturbationOracle
from watermark_remover.textutil import find_word_spans, splice_span


MARKDOWN = """# Heading

- item one
- item two

Paragraph   with  spacing.
"""

CODE = "def fn(x):\n    return x + 1\n\ndef g(y):\n    return y * 2\n"

CRLF = "line one\r\nline two\r\nline three with more words here please\r\n"


def test_find_word_spans_offsets():
    text = "alpha  beta\ngamma"
    spans = find_word_spans(text)
    assert [s.text for s in spans] == ["alpha", "beta", "gamma"]
    assert text[spans[0].start : spans[0].end] == "alpha"
    assert text[spans[1].start : spans[1].end] == "beta"


def test_splice_preserves_outside_bytes():
    text = MARKDOWN
    spans = find_word_spans(text)
    # replace "item" (second bullet word area)
    # pick a middle word
    w = spans[3]
    candidate = splice_span(text, w.start, w.end, "ELEMENT")
    assert candidate[: w.start] == text[: w.start]
    assert candidate[w.start + len("ELEMENT") :] == text[w.end :]
    assert candidate.count("\n") == text.count("\n")


def test_span_proposal_preserves_bytes_outside_span():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="Write markdown notes.",
        seed=0,
        span_words_min=2,
        span_words_max=3,
    )
    client = LLMClient(cfg)
    oracle = PerturbationOracle(client, cfg)
    prop = oracle.propose(MARKDOWN, prompt=cfg.context_prompt)
    assert prop.kind == "span"
    assert prop.char_start is not None and prop.char_end is not None
    # Outside span must match original byte-for-byte
    assert prop.text[: prop.char_start] == MARKDOWN[: prop.char_start]
    rep_len = len(prop.replacement or "")
    assert prop.text[prop.char_start + rep_len :] == MARKDOWN[prop.char_end :]
    # Multi-space region outside the chosen span remains if not inside the span
    outside = prop.text[: prop.char_start] + prop.text[prop.char_start + rep_len :]
    if "  with  " in MARKDOWN[: prop.char_start] + MARKDOWN[prop.char_end :]:
        assert "  with  " in outside


def test_span_proposal_preserves_code_layout():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="Write a function.",
        seed=1,
        span_words_min=2,
        span_words_max=3,
    )
    prop = PerturbationOracle(LLMClient(cfg), cfg).propose(CODE, prompt=cfg.context_prompt)
    assert prop.kind == "span"
    # Indentation and newlines outside the span are untouched
    assert prop.text[: prop.char_start] == CODE[: prop.char_start]
    rep_len = len(prop.replacement or "")
    assert prop.text[prop.char_start + rep_len :] == CODE[prop.char_end :]
    assert "def " in prop.text
    assert "    return" in prop.text


def test_span_proposal_crlf():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="lines",
        seed=2,
        span_words_min=2,
        span_words_max=4,
    )
    prop = PerturbationOracle(LLMClient(cfg), cfg).propose(CRLF, prompt=cfg.context_prompt)
    assert prop.kind == "span"
    assert prop.text[: prop.char_start] == CRLF[: prop.char_start]
    assert prop.text[prop.char_start + len(prop.replacement or "") :] == CRLF[prop.char_end :]


def test_span_that_avoids_newlines_keeps_newline_count():
    """When the selected span has no newlines, total newline count is unchanged."""
    text = "one two three four five six seven eight nine ten"
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="words",
        seed=0,
        span_words_min=2,
        span_words_max=3,
    )
    prop = PerturbationOracle(LLMClient(cfg), cfg).propose(text, prompt=cfg.context_prompt)
    assert prop.kind == "span"
    assert prop.text.count("\n") == text.count("\n")
    assert "\n" not in (prop.original_span or "")


def test_multiline_prose_span_never_includes_newline():
    text = "alpha beta gamma delta\nepsilon zeta eta theta\n"
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="words",
        seed=3,
        span_words_min=2,
        span_words_max=4,
    )
    for seed in range(20):
        prop = PerturbationOracle(
            LLMClient(cfg), cfg.with_overrides(seed=seed), rng=random.Random(seed)
        ).propose(text, prompt="words")
        assert "\n" not in (prop.original_span or "")
        assert prop.text.count("\n") == text.count("\n")


def _words(n: int) -> str:
    return " ".join(f"word{i:04d}" for i in range(n))


@pytest.mark.parametrize("n_words", [200, 500, 1000])
def test_paper_mode_default_gates_accept_local_spans(n_words):
    """Default min_document_edit_ratio must not block 4–8 word span transitions."""
    text = _words(n_words) + "."
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="Generate a long word list.",
        target_accepted_steps=3,
        max_proposals=20,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        allowed_degradation=1.0,  # quality always ok in dry-run relative terms
        seed=42,
        span_words_min=4,
        span_words_max=8,
        # keep default min_document_edit_ratio=0.08 — must NOT apply to spans
    )
    result = WatermarkRemover(cfg).remove(text, prompt=cfg.context_prompt)
    assert result.proposal_count >= 1
    # At least one accepted span transition expected under dry-run
    assert result.accepted_transitions >= 1, (
        f"accepted=0 for {n_words} words; reasons="
        f"{ {log.reason for log in result.logs} }"
    )
    no_transition = sum(1 for log in result.logs if log.reason == "no_transition")
    # Should not be ALL no_transition
    assert no_transition < result.proposal_count
