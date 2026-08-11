"""Detector protocol and shared result types."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable


class VerificationStatus(str, Enum):
    """Whether watermark removal was measured (not merely that text changed)."""

    VERIFIED_REMOVED = "verified_removed"
    """before was watermarked AND after is clear."""

    VERIFIED_FAILED = "verified_failed"
    """before was watermarked AND after is still watermarked."""

    NOT_WATERMARKED_INITIAL = "not_watermarked_initial"
    """Detector ran; input was clear and output remained clear."""

    DETECTOR_POSITIVE_AFTER_CLEAR = "detector_positive_after_clear"
    """Input was clear, but after rewriting the detector reports watermarked.
    Not a successful removal — rewriting introduced a positive detection.
    """

    UNVERIFIED = "unverified"
    """No detector, detector skipped, or non-finite scores."""


@dataclass(frozen=True)
class DetectionResult:
    score: float
    """Scheme-specific score (e.g. z-score). Higher usually ⇒ more watermarked."""

    threshold: float
    """Decision threshold used for ``is_watermarked``."""

    is_watermarked: bool
    p_value: float | None = None
    scheme: str = "unknown"
    details: str = ""

    def summary(self) -> str:
        pv = f" p={self.p_value:.4g}" if self.p_value is not None else ""
        flag = "WATERMARKED" if self.is_watermarked else "clear"
        score_s = f"{self.score:.4f}" if math.isfinite(self.score) else "nan"
        thr_s = f"{self.threshold:.4f}" if math.isfinite(self.threshold) else "nan"
        return f"{self.scheme}: score={score_s} thr={thr_s} {flag}{pv}"

    @property
    def is_usable(self) -> bool:
        """False for null / NaN scores that must not drive verification."""
        if self.scheme in ("null",):
            return False
        return math.isfinite(self.score) and math.isfinite(self.threshold)


@runtime_checkable
class Detector(Protocol):
    """Minimal detector interface for before/after verification."""

    name: str

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        """Score ``text`` under this watermark scheme."""
        ...


def verification_from_pair(
    before: DetectionResult | None,
    after: DetectionResult | None,
) -> VerificationStatus:
    """Map before/after detector outcomes to a verification status.

    Combinations:
      missing / unusable → UNVERIFIED
      before clear, after clear → NOT_WATERMARKED_INITIAL
      before clear, after watermarked → DETECTOR_POSITIVE_AFTER_CLEAR
      before watermarked, after watermarked → VERIFIED_FAILED
      before watermarked, after clear → VERIFIED_REMOVED
    """
    if before is None or after is None:
        return VerificationStatus.UNVERIFIED
    if not before.is_usable or not after.is_usable:
        return VerificationStatus.UNVERIFIED
    if not before.is_watermarked:
        if after.is_watermarked:
            return VerificationStatus.DETECTOR_POSITIVE_AFTER_CLEAR
        return VerificationStatus.NOT_WATERMARKED_INITIAL
    if after.is_watermarked:
        return VerificationStatus.VERIFIED_FAILED
    return VerificationStatus.VERIFIED_REMOVED
