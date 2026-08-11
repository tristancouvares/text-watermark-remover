"""Adapters for KGW / Unigram / EXP style detectors.

These do **not** reimplement the full schemes (secret keys, green-list hashing,
and reference scoring live in the authors' stack). They define a stable
interface for plugging in:

* Zhang et al. reference: https://github.com/hlzhang109/impossibility-watermark
* MarkLLM and other public detectors

Pass a callable ``score_fn(text) -> DetectionResult`` when you have a real
backend. Without it, ``detect`` raises ``NotImplementedError`` so callers
cannot silently claim verification.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import DetectionResult

ScoreFn = Callable[[str], DetectionResult]


class _SchemeAdapter:
    name: str
    scheme_id: str

    def __init__(
        self,
        score_fn: ScoreFn | None = None,
        *,
        threshold: float = 1.645,
        **scheme_params: Any,
    ) -> None:
        self._score_fn = score_fn
        self.threshold = threshold
        self.scheme_params = scheme_params

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        if self._score_fn is None:
            raise NotImplementedError(
                f"{self.name} requires an injected score_fn from a real detector "
                f"backend (e.g. MarkLLM or github.com/hlzhang109/impossibility-watermark). "
                f"Scheme params held: {sorted(self.scheme_params)}"
            )
        result = self._score_fn(text)
        # Ensure scheme label
        if result.scheme == "unknown":
            return DetectionResult(
                score=result.score,
                threshold=result.threshold if result.threshold == result.threshold else self.threshold,
                is_watermarked=result.is_watermarked,
                p_value=result.p_value,
                scheme=self.scheme_id,
                details=result.details,
            )
        return result


class KGWDetectorAdapter(_SchemeAdapter):
    """Kirchenbauer et al. / UMD green-list watermark detector adapter."""

    name = "kgw"
    scheme_id = "kgw"


class UnigramDetectorAdapter(_SchemeAdapter):
    """Zhao et al. Unigram watermark detector adapter."""

    name = "unigram"
    scheme_id = "unigram"


class ExpDetectorAdapter(_SchemeAdapter):
    """Kuditipudi et al. EXP watermark detector adapter."""

    name = "exp"
    scheme_id = "exp"
