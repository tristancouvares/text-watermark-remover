"""Mock z-score detector for unit tests and dry-run demos.

Not a real watermark detector. Marks text as watermarked when it contains a
configurable token fraction (simulates green-list bias on a fixed vocabulary).
"""

from __future__ import annotations

import math
import re

from .base import DetectionResult

_WORD_RE = re.compile(r"[A-Za-z']+")


class MockZScoreDetector:
    """Toy detector: elevated score when many words start with letters in a green set."""

    name = "mock_zscore"

    def __init__(
        self,
        *,
        green_letters: str = "aeiou",
        threshold: float = 1.645,
        expected_frac: float = 0.4,
    ) -> None:
        self.green = set(green_letters.lower())
        self.threshold = threshold
        self.expected_frac = expected_frac

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        words = _WORD_RE.findall(text.lower())
        n = len(words)
        if n == 0:
            return DetectionResult(
                score=0.0,
                threshold=self.threshold,
                is_watermarked=False,
                p_value=1.0,
                scheme=self.name,
                details="empty text",
            )
        green = sum(1 for w in words if w[:1] in self.green)
        frac = green / n
        # Simple z-score vs expected_frac
        se = math.sqrt(self.expected_frac * (1 - self.expected_frac) / n)
        z = (frac - self.expected_frac) / se if se > 0 else 0.0
        # One-sided normal p-value approximation
        p = 0.5 * math.erfc(z / math.sqrt(2)) if z > 0 else 1.0
        return DetectionResult(
            score=z,
            threshold=self.threshold,
            is_watermarked=z >= self.threshold,
            p_value=p,
            scheme=self.name,
            details=f"green_frac={frac:.3f} n={n}",
        )
