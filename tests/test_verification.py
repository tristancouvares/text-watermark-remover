"""Verification status: before/after combinations."""

from watermark_remover.detectors.base import (
    DetectionResult,
    VerificationStatus,
    verification_from_pair,
)
from watermark_remover import RemoverConfig, WatermarkRemover, PipelineMode
from watermark_remover.detectors import MockZScoreDetector


def _det(watermarked: bool, scheme: str = "mock") -> DetectionResult:
    return DetectionResult(
        score=3.0 if watermarked else 0.1,
        threshold=1.645,
        is_watermarked=watermarked,
        scheme=scheme,
    )


def test_before_clear_after_clear():
    assert (
        verification_from_pair(_det(False), _det(False))
        == VerificationStatus.NOT_WATERMARKED_INITIAL
    )


def test_before_clear_after_watermarked():
    assert (
        verification_from_pair(_det(False), _det(True))
        == VerificationStatus.DETECTOR_POSITIVE_AFTER_CLEAR
    )


def test_before_wm_after_clear():
    assert (
        verification_from_pair(_det(True), _det(False))
        == VerificationStatus.VERIFIED_REMOVED
    )


def test_before_wm_after_wm():
    assert (
        verification_from_pair(_det(True), _det(True))
        == VerificationStatus.VERIFIED_FAILED
    )


def test_missing_before_or_after():
    assert verification_from_pair(None, _det(False)) == VerificationStatus.UNVERIFIED
    assert verification_from_pair(_det(True), None) == VerificationStatus.UNVERIFIED


def test_null_scheme_unusable():
    nullish = DetectionResult(
        score=float("nan"), threshold=float("nan"), is_watermarked=False, scheme="null"
    )
    assert verification_from_pair(nullish, nullish) == VerificationStatus.UNVERIFIED


def test_pipeline_already_clear_skips_rewrite():
    """stop_on_detector_clear + always-clear detector → not_watermarked_initial, 0 proposals."""

    class AlwaysClear:
        name = "always_clear"

        def detect(self, text, *, prompt=None):
            return _det(False, scheme="always_clear")

    cfg = RemoverConfig(
        dry_run=True,
        mode=PipelineMode.HEURISTIC,
        target_accepted_steps=5,
        max_proposals=10,
        require_fidelity=True,
        min_fidelity_score=0.0,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        stop_on_detector_clear=True,
    )
    text = "A short always-clear document for the detector."
    result = WatermarkRemover(cfg, detector=AlwaysClear()).remove(text)
    assert result.verification_status == VerificationStatus.NOT_WATERMARKED_INITIAL
    assert result.proposal_count == 0
    assert result.rewritten == text
    assert result.stopped_reason == "already_clear"


def test_pipeline_never_reports_removed_when_never_watermarked():
    class AlwaysClear:
        name = "always_clear"

        def detect(self, text, *, prompt=None):
            return _det(False, scheme="always_clear")

    cfg = RemoverConfig(
        dry_run=True,
        stop_on_detector_clear=False,  # force walk even if clear
        target_accepted_steps=1,
        max_proposals=3,
        require_fidelity=True,
        min_fidelity_score=0.0,
        min_meaning_score=0.0,
        min_fluency_score=0.0,
        min_document_edit_ratio=0.05,
    )
    text = (
        "Another paragraph about sampling bias and green lists for watermark research "
        "with enough tokens to allow a document rewrite transition in dry-run mode."
    )
    result = WatermarkRemover(cfg, detector=AlwaysClear()).remove(text)
    assert result.verification_status == VerificationStatus.NOT_WATERMARKED_INITIAL
    assert result.verification_status != VerificationStatus.VERIFIED_REMOVED
