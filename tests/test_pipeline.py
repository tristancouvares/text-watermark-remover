"""Pipeline: verification, transitions, paper mode requirements."""

import pytest

from watermark_remover import (
    PipelineMode,
    RemoverConfig,
    VerificationStatus,
    WatermarkRemover,
)
from watermark_remover.config import Intensity


SAMPLE = (
    "Large language models can embed statistical watermarks into generated text "
    "by biasing token sampling toward a secret green list. Because the signal "
    "lives in local token statistics rather than deep semantics, quality-preserving "
    "rewriting is often enough to erase it. Additional sentences provide enough "
    "tokens for span substitution walks used in the paper-style mode."
)

PROMPT = "Explain how statistical LLM watermarks work in two short paragraphs."


def test_unverified_without_detector():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.HEURISTIC,
        target_accepted_steps=2,
        max_proposals=8,
        require_fidelity=True,
        min_fidelity_score=0.5,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_document_edit_ratio=0.05,
        chunk_size=5000,
    )
    result = WatermarkRemover(cfg).remove(SAMPLE)
    assert result.verification_status == VerificationStatus.UNVERIFIED
    assert result.before_detection is None
    assert result.after_detection is None
    assert result.rewritten
    assert result.cleaned == result.rewritten


def test_content_previews_are_private_by_default():
    cfg = RemoverConfig(
        dry_run=True,
        target_accepted_steps=1,
        max_proposals=2,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_fidelity_score=0.0,
        min_document_edit_ratio=0.0,
    )
    result = WatermarkRemover(cfg).remove(SAMPLE)
    assert result.logs
    assert all(log.preview == "" for log in result.logs)


def test_content_previews_require_explicit_opt_in():
    cfg = RemoverConfig(
        dry_run=True,
        capture_content_previews=True,
        target_accepted_steps=1,
        max_proposals=2,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_fidelity_score=0.0,
        min_document_edit_ratio=0.0,
    )
    result = WatermarkRemover(cfg).remove(SAMPLE)
    assert any(log.preview for log in result.logs)


def test_paper_mode_requires_prompt():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        target_accepted_steps=1,
        max_proposals=4,
    )
    with pytest.raises(ValueError, match="prompt"):
        WatermarkRemover(cfg).remove(SAMPLE)


def test_paper_mode_with_prompt_runs():
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt=PROMPT,
        target_accepted_steps=2,
        max_proposals=10,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        span_words_min=3,
        span_words_max=5,
        seed=0,
    )
    result = WatermarkRemover(cfg).remove(SAMPLE, prompt=PROMPT)
    assert result.mode == "paper"
    assert result.proposal_count >= 1
    assert result.baseline_quality is not None
    assert result.accepted_transitions >= 1


def test_clear_detector_is_not_verified_removed():
    from watermark_remover.detectors.base import DetectionResult

    class AlwaysClear:
        name = "always_clear"

        def detect(self, text, *, prompt=None):
            return DetectionResult(
                score=0.1, threshold=1.645, is_watermarked=False, scheme="always_clear"
            )

    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.HEURISTIC,
        target_accepted_steps=2,
        max_proposals=8,
        require_fidelity=True,
        min_fidelity_score=0.5,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_document_edit_ratio=0.05,
        chunk_size=5000,
        stop_on_detector_clear=True,
    )
    result = WatermarkRemover(cfg, detector=AlwaysClear()).remove(SAMPLE)
    assert result.verification_status == VerificationStatus.NOT_WATERMARKED_INITIAL
    assert result.verification_status != VerificationStatus.VERIFIED_REMOVED
    assert result.proposal_count == 0


def test_echo_client_no_false_accepted_transitions():
    """Identical proposals must be no_transition, not accepted."""
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.HEURISTIC,
        target_accepted_steps=3,
        max_proposals=3,
        require_fidelity=True,
        min_fidelity_score=0.0,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_document_edit_ratio=0.08,
        chunk_size=5000,
    )
    remover = WatermarkRemover(cfg)

    class EchoPerturb:
        def propose(self, text, **kwargs):
            from watermark_remover.oracles.perturbation import Proposal

            return Proposal(text=text, strategy="echo", kind="document")

    remover.perturbation = EchoPerturb()  # type: ignore[assignment]
    result = remover.remove(SAMPLE)
    assert result.accepted_transitions == 0
    assert result.proposal_count == 3
    assert result.changed is False
    assert all(log.reason == "no_transition" for log in result.logs)


def test_empty_input():
    cfg = RemoverConfig(dry_run=True)
    result = WatermarkRemover(cfg).remove("   ")
    assert result.proposal_count == 0
    assert result.rewritten.strip() == ""


def test_config_rejects_invalid():
    with pytest.raises(ValueError):
        RemoverConfig(target_accepted_steps=-1)
    with pytest.raises(ValueError):
        RemoverConfig(max_proposals=0)
    with pytest.raises(ValueError):
        RemoverConfig(temperature=5.0)
    with pytest.raises(ValueError):
        RemoverConfig(min_fidelity_score=1.5)
    cfg = RemoverConfig(intensity="medium", dry_run=True)
    assert cfg.intensity == Intensity.MEDIUM
    # deprecated alias maps
    cfg2 = RemoverConfig(min_token_edit_ratio=0.1, dry_run=True)
    assert cfg2.min_document_edit_ratio == 0.1


def test_scheme_adapter_requires_score_fn():
    from watermark_remover import KGWDetectorAdapter

    with pytest.raises(NotImplementedError):
        KGWDetectorAdapter().detect("hello")


def test_scheme_adapter_with_fn():
    from watermark_remover import DetectionResult, KGWDetectorAdapter

    def score_fn(text: str) -> DetectionResult:
        return DetectionResult(
            score=0.1, threshold=1.645, is_watermarked=False, scheme="kgw"
        )

    det = KGWDetectorAdapter(score_fn=score_fn)
    r = det.detect("hello")
    assert r.is_watermarked is False


def test_multi_chunk_paper_walk_uses_global_state():
    """Proposals should land on multiple chunks (not only chunk-0)."""
    long = ("Paragraph about watermarks and green list sampling. " * 40) + "\n\n"
    long = long * 3
    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.PAPER,
        context_prompt=PROMPT,
        target_accepted_steps=6,
        max_proposals=24,
        chunk_size=200,
        context_chars=20,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        seed=7,
        span_words_min=3,
        span_words_max=5,
    )
    result = WatermarkRemover(cfg).remove(long, prompt=PROMPT)
    assert result.chunk_count >= 2
    chunk_ids = {log.chunk_id for log in result.logs}
    assert len(chunk_ids) >= 2, f"only saw chunks {chunk_ids}"
