"""Reference-compatible KGW, Unigram, and EXP detector mathematics.

The built-in backends require the exact tokenizer, vocabulary size, key, and
scheme parameters used at generation time. KGW and EXP additionally use
PyTorch's seeded RNG to match the reference implementation. The algorithms are
adapted from Hanlin Zhang's MIT-licensed reference repository at revision
fc1da1d (``hlzhang109/impossibility-watermark``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from .base import DetectionResult

ScoreFn = Callable[[str], DetectionResult]


class Tokenizer(Protocol):
    """The subset of a Hugging Face tokenizer required by the detectors."""

    vocab_size: int

    def encode(self, text: str, *, add_special_tokens: bool = False) -> Sequence[int]: ...


class _SchemeAdapter:
    name: str
    scheme_id: str

    def __init__(
        self,
        score_fn: ScoreFn | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        vocab_size: int | None = None,
        threshold: float,
        **scheme_params: Any,
    ) -> None:
        self._score_fn = score_fn
        self.tokenizer = tokenizer
        self.vocab_size = int(vocab_size or getattr(tokenizer, "vocab_size", 0))
        self.threshold = float(threshold)
        self.scheme_params = scheme_params
        if score_fn is None and tokenizer is not None and self.vocab_size < 2:
            raise ValueError(f"{self.name} requires vocab_size >= 2")

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        if self._score_fn is not None:
            result = self._score_fn(text)
            if result.scheme != "unknown":
                return result
            return DetectionResult(
                score=result.score,
                threshold=result.threshold,
                is_watermarked=result.is_watermarked,
                p_value=result.p_value,
                scheme=self.scheme_id,
                details=result.details,
            )
        if self.tokenizer is None:
            raise NotImplementedError(
                f"{self.name} requires tokenizer=... (or an injected score_fn). "
                "Use the exact tokenizer and parameters used to create the watermark."
            )
        token_ids = _encode(self.tokenizer, text, self.vocab_size)
        return self._detect_ids(token_ids)

    def _detect_ids(self, token_ids: list[int]) -> DetectionResult:
        raise NotImplementedError


class KGWDetectorAdapter(_SchemeAdapter):
    """KGW green-list detector using reference-compatible PyTorch seeding."""

    name = "kgw"
    scheme_id = "kgw"

    def __init__(
        self,
        score_fn: ScoreFn | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        vocab_size: int | None = None,
        gamma: float = 0.5,
        hash_key: int = 15_485_863,
        prefix_length: int = 1,
        threshold: float = 4.0,
        device: str = "cpu",
    ) -> None:
        if not 0 < gamma < 1:
            raise ValueError("kgw gamma must be in (0, 1)")
        if prefix_length < 1:
            raise ValueError("kgw prefix_length must be >= 1")
        super().__init__(
            score_fn,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            threshold=threshold,
            gamma=float(gamma),
            hash_key=int(hash_key),
            prefix_length=int(prefix_length),
            device=str(device),
        )

    def _detect_ids(self, token_ids: list[int]) -> DetectionResult:
        torch = _require_torch("KGW")
        gamma = self.scheme_params["gamma"]
        prefix_length = self.scheme_params["prefix_length"]
        scored = len(token_ids) - prefix_length
        if scored < 1:
            raise ValueError(f"KGW needs more than {prefix_length} tokenizer tokens")
        device = self.scheme_params["device"]
        rng = torch.Generator(device=device)
        green_count = 0
        green_size = int(self.vocab_size * gamma)
        for index in range(prefix_length, len(token_ids)):
            prefix_product = math.prod(token_ids[index - prefix_length : index])
            previous = prefix_product % self.vocab_size
            rng.manual_seed(self.scheme_params["hash_key"] * previous)
            green = torch.randperm(self.vocab_size, generator=rng, device=device)[:green_size]
            if bool((green == token_ids[index]).any()):
                green_count += 1
        score = (green_count - gamma * scored) / math.sqrt(scored * gamma * (1 - gamma))
        return DetectionResult(
            score=score,
            threshold=self.threshold,
            is_watermarked=score > self.threshold,
            p_value=0.5 * math.erfc(score / math.sqrt(2)),
            scheme=self.scheme_id,
            details=f"tokens={scored}; green={green_count}; gamma={gamma}",
        )


class UnigramDetectorAdapter(_SchemeAdapter):
    """Zhao et al. fixed green-list (Unigram) detector."""

    name = "unigram"
    scheme_id = "unigram"

    def __init__(
        self,
        score_fn: ScoreFn | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        vocab_size: int | None = None,
        gamma: float = 0.5,
        hash_key: int = 0,
        threshold: float = 4.0,
    ) -> None:
        if not 0 < gamma < 1:
            raise ValueError("unigram gamma must be in (0, 1)")
        super().__init__(
            score_fn,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            threshold=threshold,
            gamma=float(gamma),
            hash_key=int(hash_key),
        )

    def _detect_ids(self, token_ids: list[int]) -> DetectionResult:
        if not token_ids:
            raise ValueError("Unigram needs at least one tokenizer token")
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Unigram backend requires the 'detectors' extra (numpy)") from exc
        green_size = int(self.scheme_params["gamma"] * self.vocab_size)
        mask = np.array([True] * green_size + [False] * (self.vocab_size - green_size))
        key = np.int64(self.scheme_params["hash_key"])
        seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        rng.shuffle(mask)
        _validate_token_ids(token_ids, self.vocab_size, self.name)
        green_count = sum(bool(mask[token_id]) for token_id in token_ids)
        gamma = self.scheme_params["gamma"]
        count = len(token_ids)
        score = (green_count - gamma * count) / math.sqrt(count * gamma * (1 - gamma))
        return DetectionResult(
            score=score,
            threshold=self.threshold,
            is_watermarked=score > self.threshold,
            p_value=0.5 * math.erfc(score / math.sqrt(2)),
            scheme=self.scheme_id,
            details=f"tokens={count}; green={green_count}; gamma={gamma}",
        )


class ExpDetectorAdapter(_SchemeAdapter):
    """Kuditipudi et al. exponential-race detector used by the reference stack."""

    name = "exp"
    scheme_id = "exp"

    def __init__(
        self,
        score_fn: ScoreFn | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        vocab_size: int | None = None,
        hash_key: int = 42,
        prefix_length: int = 5,
        threshold: float = 2.0,
    ) -> None:
        if prefix_length < 1:
            raise ValueError("exp prefix_length must be >= 1")
        super().__init__(
            score_fn,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            threshold=threshold,
            hash_key=int(hash_key),
            prefix_length=int(prefix_length),
        )

    def _detect_ids(self, token_ids: list[int]) -> DetectionResult:
        torch = _require_torch("EXP")
        prefix_length = self.scheme_params["prefix_length"]
        scored = len(token_ids) - prefix_length
        if scored < 1:
            raise ValueError(f"EXP needs more than {prefix_length} tokenizer tokens")
        _validate_token_ids(token_ids, self.vocab_size, self.name)
        rng = torch.Generator(device="cpu")
        total = 0.0
        for index in range(prefix_length, len(token_ids)):
            prefix_product = math.prod(token_ids[index - prefix_length : index])
            previous = prefix_product % self.vocab_size
            rng.manual_seed(self.scheme_params["hash_key"] * previous)
            random_numbers = torch.rand(self.vocab_size, generator=rng)
            r = float(random_numbers[token_ids[index]])
            total += math.log(1 / (1 - r))
        score = total / scored
        return DetectionResult(
            score=score,
            threshold=self.threshold,
            is_watermarked=score > self.threshold,
            p_value=_integer_gamma_survival(scored, total),
            scheme=self.scheme_id,
            details=f"tokens={scored}; prefix_length={prefix_length}",
        )


def load_huggingface_tokenizer(model_name: str) -> Tokenizer:
    """Load a tokenizer lazily from the optional ``detectors`` dependency set."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Detector tokenizer loading requires: pip install 'text-watermark-remover[detectors]'"
        ) from exc
    return AutoTokenizer.from_pretrained(model_name)


def _encode(tokenizer: Tokenizer | None, text: str, vocab_size: int) -> list[int]:
    assert tokenizer is not None
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    token_ids = [int(value) for value in encoded]
    _validate_token_ids(token_ids, vocab_size, "tokenizer")
    return token_ids


def _validate_token_ids(token_ids: list[int], vocab_size: int, scheme: str) -> None:
    if any(token_id < 0 or token_id >= vocab_size for token_id in token_ids):
        raise ValueError(f"{scheme} tokenizer returned an id outside vocab_size={vocab_size}")


def _require_torch(scheme: str) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"{scheme} reference-compatible RNG requires: "
            "pip install 'text-watermark-remover[detectors]'"
        ) from exc
    return torch


def _integer_gamma_survival(shape: int, value: float) -> float | None:
    """Survival function for Gamma(integer shape, scale=1), without SciPy."""
    if shape < 1 or value < 0 or not math.isfinite(value):
        return None
    # Q(n, x) = exp(-x) * sum(x**k/k!, k=0..n-1). Compute in
    # log-space to stay finite for long documents.
    logs = [0.0]
    log_value = math.log(value) if value > 0 else float("-inf")
    for k in range(1, shape):
        logs.append(k * log_value - math.lgamma(k + 1))
    peak = max(logs)
    log_sum = peak + math.log(sum(math.exp(item - peak) for item in logs))
    return min(1.0, max(0.0, math.exp(min(0.0, -value + log_sum))))
