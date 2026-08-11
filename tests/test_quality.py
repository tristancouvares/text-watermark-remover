"""Quality gate: local overall, fail-closed, baseline rule."""

import pytest

from watermark_remover.config import RemoverConfig
from watermark_remover.oracles.quality import (
    QualityScore,
    parse_quality_dict_for_tests,
)
from watermark_remover.oracles import quality as quality_mod


def test_contradictory_overall_is_ignored():
    """Model cannot pass by setting overall=1 with zero components."""
    score = parse_quality_dict_for_tests(
        {"meaning_score": 0, "fluency_score": 0, "overall": 1, "notes": "lie"}
    )
    assert score.overall == pytest.approx(0.0)
    assert score.overall < 0.72


def test_local_overall_weights():
    score = parse_quality_dict_for_tests(
        {"meaning_score": 1.0, "fluency_score": 0.0, "notes": ""}
    )
    assert score.overall == pytest.approx(0.6)


def test_prompt_quality_uses_fitness_field():
    score = parse_quality_dict_for_tests(
        {"prompt_fitness": 0.8, "fluency_score": 0.5, "notes": ""},
        criterion="prompt",
    )
    assert score.overall == pytest.approx(0.6 * 0.8 + 0.4 * 0.5)


def test_accept_paper_rejects_worse_than_baseline(monkeypatch):
    """Absolutely 'good' candidate still rejected if below baseline - degradation."""
    cfg = RemoverConfig(
        dry_run=True,
        mode="heuristic",  # config only; we call accept_paper directly
        allowed_degradation=0.0,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        context_prompt="Write an essay",
    )
    from watermark_remover.client import LLMClient
    from watermark_remover.oracles.quality import QualityOracle

    client = LLMClient(cfg)
    oracle = QualityOracle(client, cfg)

    baseline = QualityScore(0.95, 0.95, 0.95, criterion="prompt")

    def fake_score(*, prompt, response):
        # Candidate is "good" absolutely (0.80) but worse than baseline 0.95
        return QualityScore(0.80, 0.80, 0.80, criterion="prompt")

    monkeypatch.setattr(oracle, "score_prompt_quality", fake_score)
    ok, score, reason = oracle.accept_paper(
        prompt="Write an essay",
        candidate="A perfectly fine essay body.",
        baseline=baseline,
    )
    assert ok is False
    assert "below_baseline" in reason


def test_accept_paper_allows_within_degradation(monkeypatch):
    cfg = RemoverConfig(
        dry_run=True,
        allowed_degradation=0.2,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
    )
    from watermark_remover.client import LLMClient
    from watermark_remover.oracles.quality import QualityOracle

    oracle = QualityOracle(LLMClient(cfg), cfg)
    baseline = QualityScore(0.90, 0.90, 0.90, criterion="prompt")

    monkeypatch.setattr(
        oracle,
        "score_prompt_quality",
        lambda **kw: QualityScore(0.75, 0.75, 0.75, criterion="prompt"),
    )
    ok, _, reason = oracle.accept_paper(
        prompt="x", candidate="y", baseline=baseline
    )
    assert ok is True
    assert reason == "ok"


def test_infinity_rejected():
    from watermark_remover.oracles.quality import QualityParseError, _clamp01

    with pytest.raises(QualityParseError):
        _clamp01(float("inf"))
    with pytest.raises(QualityParseError):
        _clamp01(float("-inf"))
    with pytest.raises(QualityParseError):
        _clamp01(float("nan"))


def test_parse_fail_rejects(monkeypatch):
    cfg = RemoverConfig(dry_run=True, min_meaning_score=0.0, min_fluency_score=0.0)
    from watermark_remover.client import LLMClient
    from watermark_remover.oracles.quality import QualityOracle

    oracle = QualityOracle(LLMClient(cfg), cfg)
    baseline = QualityScore(0.5, 0.5, 0.5, criterion="prompt")

    monkeypatch.setattr(
        oracle,
        "score_prompt_quality",
        lambda **kw: QualityScore(
            0.0, 0.0, 0.0, notes="parse_fail", parse_ok=False, criterion="prompt"
        ),
    )
    ok, score, reason = oracle.accept_paper(
        prompt="x", candidate="y", baseline=baseline
    )
    assert ok is False
    assert reason == "quality_parse_failed"
    assert score.parse_ok is False


def test_provider_notes_are_private_by_default(monkeypatch):
    from watermark_remover.client import LLMClient
    from watermark_remover.oracles.quality import QualityOracle

    cfg = RemoverConfig(dry_run=True)
    client = LLMClient(cfg)
    monkeypatch.setattr(
        client,
        "complete_structured",
        lambda **kwargs: {
            "prompt_fitness": 0.9,
            "fluency_score": 0.9,
            "notes": "TOP SECRET copied from response",
        },
    )
    score = QualityOracle(client, cfg).score_prompt_quality(
        prompt="prompt", response="response"
    )
    assert score.notes == ""


def test_provider_notes_require_explicit_opt_in(monkeypatch):
    from watermark_remover.client import LLMClient
    from watermark_remover.oracles.quality import QualityOracle

    cfg = RemoverConfig(dry_run=True, capture_model_notes=True)
    client = LLMClient(cfg)
    monkeypatch.setattr(
        client,
        "complete_structured",
        lambda **kwargs: {
            "prompt_fitness": 0.9,
            "fluency_score": 0.9,
            "notes": "retained by explicit opt-in",
        },
    )
    score = QualityOracle(client, cfg).score_prompt_quality(
        prompt="prompt", response="response"
    )
    assert score.notes == "retained by explicit opt-in"
