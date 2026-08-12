"""Watermark detectors.

Without a detector, the pipeline can only rewrite text. It **cannot** claim
removal. Plug in KGW / Unigram / EXP via :class:`Detector` adapters when you
have scheme parameters (secret key, green-list hash, etc.).
"""

from .base import DetectionResult, Detector, VerificationStatus, verification_from_pair
from .mock import MockZScoreDetector
from .null import NullDetector
from .schemes import (
    ExpDetectorAdapter,
    KGWDetectorAdapter,
    UnigramDetectorAdapter,
    load_huggingface_tokenizer,
)

__all__ = [
    "DetectionResult",
    "Detector",
    "VerificationStatus",
    "verification_from_pair",
    "NullDetector",
    "MockZScoreDetector",
    "KGWDetectorAdapter",
    "UnigramDetectorAdapter",
    "ExpDetectorAdapter",
    "load_huggingface_tokenizer",
]
