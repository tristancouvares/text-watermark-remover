"""Span selection must not cross structural / line boundaries."""

import random

import pytest

from watermark_remover import PipelineMode, RemoverConfig
from watermark_remover.client import LLMClient
from watermark_remover.oracles.perturbation import NoEligibleSpanError, PerturbationOracle
from watermark_remover.textutil import (
    enumerate_span_sites,
    find_word_spans,
    group_word_spans_by_line,
    is_markdown_structural_token,
)


ADVERSARIAL_MD = """# Title Heading Here

first second third fourth fifth sixth seventh eighth

- item one has several words in a row
- item two continues with more prose words

## Section Two

Paragraph with enough words on a single line for a four word span selection.
Another line with multiple content words available for safe selection.

```
code line should keep its form
```

	indented	line	with	tabs	and	words	here
"""

CRLF_MD = (
    "# Heading CRLF\r\n"
    "\r\n"
    "alpha beta gamma delta epsilon zeta eta theta\r\n"
    "- bullet one two three four five\r\n"
    "plain line again with words enough\r\n"
)


def test_structural_tokens_detected():
    assert is_markdown_structural_token("-")
    assert is_markdown_structural_token("##")
    assert is_markdown_structural_token("1.")
    assert not is_markdown_structural_token("item")
    assert not is_markdown_structural_token("Heading")


def test_line_runs_never_cross_newlines():
    spans = find_word_spans(ADVERSARIAL_MD)
    runs = group_word_spans_by_line(ADVERSARIAL_MD, spans)
    for run in runs:
        if len(run) < 2:
            continue
        for a, b in zip(run, run[1:]):
            between = ADVERSARIAL_MD[a.end : b.start]
            assert "\n" not in between and "\r" not in between


def test_sites_have_no_newlines_in_original_span():
    sites = enumerate_span_sites(
        ADVERSARIAL_MD, min_words=4, max_words=8, preserve_formatting=True
    )
    assert sites, "expected some within-line sites on adversarial markdown"
    for site in sites:
        assert "\n" not in site.original_span
        assert "\r" not in site.original_span
        # Should not start with structural markers as sole first token when filtered
        first = site.original_span.split()[0]
        assert not is_markdown_structural_token(first)


def test_100_seed_span_preserves_structure():
    """100 random seeds: newline/CRLF counts and structure markers survive."""
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="Write structured notes.",
        preserve_formatting=True,
        span_words_min=4,
        span_words_max=8,
    )
    client = LLMClient(cfg)
    samples = [ADVERSARIAL_MD, CRLF_MD]
    for text in samples:
        orig_nl = text.count("\n")
        orig_cr = text.count("\r")
        orig_hashes = text.count("#")
        for seed in range(100):
            cfg_seed = cfg.with_overrides(seed=seed)
            oracle = PerturbationOracle(client, cfg_seed, rng=random.Random(seed))
            try:
                prop = oracle.propose(text, prompt=cfg.context_prompt)
            except NoEligibleSpanError:
                pytest.fail(f"no eligible span for seed={seed}")
            assert prop.kind == "span"
            assert prop.original_span is not None
            assert "\n" not in prop.original_span
            assert "\r" not in prop.original_span
            assert prop.text.count("\n") == orig_nl
            assert prop.text.count("\r") == orig_cr
            # Outside-span bytes identical
            assert prop.text[: prop.char_start] == text[: prop.char_start]
            rep = prop.replacement or ""
            assert prop.text[prop.char_start + len(rep) :] == text[prop.char_end :]
            # Headings / list prefixes outside the span remain; global # count
            # may drop only if span somehow included # — it must not
            assert prop.text.count("#") == orig_hashes or "#" not in (prop.original_span or "")
            # Bullet lines still start with "- " where they did
            for line_o, line_c in zip(text.splitlines(), prop.text.splitlines()):
                if line_o.lstrip().startswith("- "):
                    assert line_c.lstrip().startswith("- "), (
                        f"seed={seed} lost list prefix: {line_o!r} → {line_c!r}"
                    )
                if line_o.lstrip().startswith("#"):
                    # heading marker retained at line start
                    assert line_c.lstrip().startswith("#"), (
                        f"seed={seed} lost heading: {line_o!r} → {line_c!r}"
                    )


def test_paper_mode_no_document_fallback_on_short_structural_core():
    """A core that is only markdown markers must not become a document rewrite."""
    text = "#\n-\n*\n"
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="x",
        preserve_formatting=True,
        seed=0,
    )
    oracle = PerturbationOracle(LLMClient(cfg), cfg, rng=random.Random(0))
    with pytest.raises(NoEligibleSpanError):
        oracle.propose(text, prompt="x")


def test_short_prose_line_uses_lower_span_length_not_document():
    """A 2-word line is still a span proposal (lowered length), not document."""
    text = "hello world\n"
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt="x",
        span_words_min=4,
        span_words_max=8,
        seed=0,
    )
    prop = PerturbationOracle(LLMClient(cfg), cfg, rng=random.Random(0)).propose(
        text, prompt="x"
    )
    assert prop.kind == "span"
    assert prop.original_span is not None
    assert "\n" not in prop.original_span
