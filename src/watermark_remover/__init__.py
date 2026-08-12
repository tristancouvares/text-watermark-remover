"""Text rewrite / research pipeline related to statistical LLM watermarks.

This package provides:

* **heuristic mode** — multi-pass LLM rewriting with optional fidelity gates.
* **paper mode** — closer to Algorithm 1 of Zhang et al. (arXiv:2311.04378):
  fixed local span perturbations, prompt-relative quality baseline
  ``Q(x,y') >= Q(x,y) - degradation``, optional detector-driven stopping.

**Without a detector, output is only ``rewritten`` text.** Verification status
is ``unverified``. Do not treat ``changed=True`` as watermark removal.

The paper's impossibility result is *conditional* on quality and perturbation
oracle assumptions (including mixing). This code does not prove those hold.
"""

from .config import Intensity, PipelineMode, Provider, RemoverConfig
from .detectors import (
    DetectionResult,
    Detector,
    ExpDetectorAdapter,
    KGWDetectorAdapter,
    MockZScoreDetector,
    NullDetector,
    UnigramDetectorAdapter,
    VerificationStatus,
    load_huggingface_tokenizer,
    verification_from_pair,
)
from .pipeline import RemovalResult, WatermarkRemover

__version__ = "0.4.0"
__all__ = [
    "Intensity",
    "PipelineMode",
    "Provider",
    "RemoverConfig",
    "RemovalResult",
    "WatermarkRemover",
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
    "__version__",
]
