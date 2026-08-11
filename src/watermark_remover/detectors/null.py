"""Null detector: explicitly marks verification as not run."""

from __future__ import annotations

from .base import DetectionResult


class NullDetector:
    """Placeholder when no real detector is configured."""

    name = "null"

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        return DetectionResult(
            score=float("nan"),
            threshold=float("nan"),
            is_watermarked=False,
            scheme="null",
            details="No detector configured; verification not run.",
        )
