"""Configuration for the rewrite / research-attack pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from urllib.parse import urlparse


class PipelineMode(str, Enum):
    """Explicit product modes — do not blend their guarantees.

    * ``heuristic`` — multi-pass source-preserving rewriter. Makes **no**
      watermark-removal claim without a detector.
    * ``paper`` — closer to Zhang et al. Algorithm 1: fixed local span
      perturbation kernel, prompt-relative quality baseline
      ``Q(x, y') >= Q(x, y) - degradation``, detector-driven stopping when
      a detector is supplied. Theorem still conditional on oracle mixing.
    """

    HEURISTIC = "heuristic"
    PAPER = "paper"


class Intensity(str, Enum):
    """Heuristic-mode rewrite aggression only (ignored by span kernel)."""

    LIGHT = "light"
    MEDIUM = "medium"
    AGGRESSIVE = "aggressive"
    MAX = "max"


class Provider(str, Enum):
    """Known API providers. Each binds base_url + credential env var."""

    LOCAL = "local"
    XAI = "xai"
    CUSTOM = "custom"


# Provider → (default base_url, required api_key_env, allowed hostnames)
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


PROVIDER_DEFAULTS: dict[Provider, tuple[str, str | None, frozenset[str]]] = {
    Provider.LOCAL: ("http://127.0.0.1:11434/v1", None, LOOPBACK_HOSTS),
    Provider.XAI: ("https://api.x.ai/v1", "XAI_API_KEY", frozenset({"api.x.ai"})),
}

# Credential env vars reserved for known providers — custom may not use these.
_RESERVED_KEY_ENVS = frozenset({"XAI_API_KEY"})


@dataclass
class RemoverConfig:
    """Runtime configuration. Invalid states raise in ``__post_init__``."""

    # --- Mode ---
    mode: PipelineMode = PipelineMode.HEURISTIC

    # --- Provider / API (explicit coupling; no cross-provider key fallback) ---
    provider: Provider = Provider.XAI
    model: str | None = None
    base_url: str | None = None
    """If None, taken from provider defaults. Overrides forbidden for known providers."""

    api_key_env: str | None = None
    """If None, taken from provider defaults. Required for CUSTOM; must not be reserved."""

    judge_model: str | None = None
    """Optional separate model for the quality oracle (defaults to ``model``)."""

    temperature: float = 0.85
    """Fixed proposal temperature for the whole run (not ramped by step)."""

    max_tokens: int = 8192

    request_timeout_seconds: float = 120.0
    """Per-request timeout passed to the OpenAI-compatible client."""

    max_api_retries: int = 2
    """Bounded SDK retries for timeouts, connection errors, and retryable statuses."""

    # --- Walk budget ---
    target_accepted_steps: int = 8
    """Stop after this many *accepted transitions* (paper-style budget)."""

    max_proposals: int = 64
    """Hard cap on proposal attempts (including rejected / no-transition)."""

    # --- Quality (paper-faithful) ---
    allowed_degradation: float = 0.0
    """Accept when Q(prompt, candidate) >= baseline - allowed_degradation."""

    min_meaning_score: float = 0.55
    """Hard floor on meaning component (always enforced)."""

    min_fluency_score: float = 0.55
    """Hard floor on fluency component (always enforced)."""

    # --- Fidelity gate (optional; NOT the paper's Q) ---
    require_fidelity: bool = False
    """If True, also require source-relative semantic fidelity (heuristic product)."""

    min_fidelity_score: float = 0.72
    """Used only when require_fidelity is True."""

    # --- Transition gates ---
    min_document_edit_ratio: float = 0.08
    """Minimum normalized token edit distance for *document* proposals."""

    # Back-compat alias accepted in __post_init__ via field remapping if passed
    min_token_edit_ratio: float | None = None
    """Deprecated alias for min_document_edit_ratio."""

    # --- Span kernel (paper mode) ---
    span_words_min: int = 4
    span_words_max: int = 8

    # --- Heuristic strategies (fixed mixture, sampled each proposal) ---
    intensity: Intensity = Intensity.MEDIUM
    strategy_weights: dict[str, float] = field(
        default_factory=lambda: {
            "paraphrase": 0.35,
            "restructure": 0.25,
            "synonym_heavy": 0.25,
            "backtranslate_style": 0.15,
        }
    )

    # --- Chunking ---
    chunk_size: int = 1800
    """Max characters per *owned core* (non-overlapping)."""

    context_chars: int = 200
    """Read-only neighbor context supplied to the model; not rewritten."""

    # --- Prompt ---
    context_prompt: str | None = None
    """Original generation prompt x. **Required** in paper mode."""

    # --- Style ---
    preserve_formatting: bool = True
    target_language: str | None = None
    extra_system_notes: str = ""

    # --- Runtime ---
    dry_run: bool = False
    seed: int | None = None

    capture_content_previews: bool = False
    """Retain candidate text previews in ``StepLog``. Off by default for privacy."""

    capture_model_notes: bool = False
    """Retain provider-generated quality notes. Off by default for privacy."""

    retain_sensitive_error_details: bool = False
    """Keep chained provider exceptions for private debugging. Off by default."""

    # --- Stopping ---
    stop_on_detector_clear: bool = True
    """If a detector is present and text is no longer watermarked, stop early.
    Also returns immediately without rewriting when the *initial* text is clear.
    """

    min_changed_token_coverage: float | None = None
    """Optional stop when fraction of tokens differing from original exceeds this."""

    def __post_init__(self) -> None:
        self.mode = _as_enum(self.mode, PipelineMode, "mode")
        self.provider = _as_enum(self.provider, Provider, "provider")
        self.intensity = _as_enum(self.intensity, Intensity, "intensity")

        # Deprecated alias
        if self.min_token_edit_ratio is not None:
            self.min_document_edit_ratio = float(self.min_token_edit_ratio)
        self.min_token_edit_ratio = None

        if self.provider == Provider.CUSTOM:
            if not self.base_url:
                raise ValueError("provider=custom requires base_url")
            if not self.api_key_env:
                raise ValueError("provider=custom requires api_key_env")
            if self.api_key_env in _RESERVED_KEY_ENVS:
                raise ValueError(
                    f"provider=custom cannot use reserved api_key_env={self.api_key_env!r}; "
                    "use a separately named credential variable"
                )
            _validate_base_url(self.base_url, allowed_hosts=None, provider="custom")
        else:
            default_url, default_env, allowed_hosts = PROVIDER_DEFAULTS[self.provider]
            if self.provider == Provider.LOCAL:
                if self.api_key_env is not None:
                    raise ValueError("provider=local does not accept api_key_env")
            else:
                if self.api_key_env is None:
                    self.api_key_env = default_env
                elif self.api_key_env != default_env:
                    raise ValueError(
                        f"provider={self.provider.value} requires api_key_env={default_env!r}, "
                        f"got {self.api_key_env!r}"
                    )
            if self.base_url is None:
                self.base_url = default_url
            else:
                # Known providers: base_url may only be the default host (path may vary)
                _validate_base_url(
                    self.base_url,
                    allowed_hosts=allowed_hosts,
                    provider=self.provider.value,
                    allow_http_loopback=self.provider == Provider.LOCAL,
                )

        if self.model is None:
            self.model = "llama3.2" if self.provider == Provider.LOCAL else "grok-4.5"
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must not be empty")

        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be in [0, 2]")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if not (1.0 <= self.request_timeout_seconds <= 600.0):
            raise ValueError("request_timeout_seconds must be in [1, 600]")
        if not (0 <= self.max_api_retries <= 10):
            raise ValueError("max_api_retries must be in [0, 10]")
        if self.target_accepted_steps < 1:
            raise ValueError("target_accepted_steps must be >= 1")
        if self.max_proposals < 1:
            raise ValueError("max_proposals must be >= 1")
        if not (0.0 <= self.allowed_degradation <= 1.0):
            raise ValueError("allowed_degradation must be in [0, 1]")
        for name, val in (
            ("min_meaning_score", self.min_meaning_score),
            ("min_fluency_score", self.min_fluency_score),
            ("min_fidelity_score", self.min_fidelity_score),
            ("min_document_edit_ratio", self.min_document_edit_ratio),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        if self.span_words_min < 1 or self.span_words_max < self.span_words_min:
            raise ValueError("require 1 <= span_words_min <= span_words_max")
        if self.chunk_size < 20:
            raise ValueError("chunk_size must be >= 20")
        if self.context_chars < 0:
            raise ValueError("context_chars must be >= 0")
        if self.min_changed_token_coverage is not None:
            if not (0.0 < self.min_changed_token_coverage <= 1.0):
                raise ValueError("min_changed_token_coverage must be in (0, 1]")

        weights = {k: float(v) for k, v in self.strategy_weights.items() if float(v) > 0}
        if not weights:
            raise ValueError("strategy_weights must have at least one positive weight")
        total = sum(weights.values())
        self.strategy_weights = {k: v / total for k, v in weights.items()}

    def resolved_judge_model(self) -> str:
        return self.judge_model or self.model

    def with_overrides(self, **kwargs: Any) -> RemoverConfig:
        data = {**self.__dict__, **kwargs}
        return RemoverConfig(**data)


def _validate_base_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] | None,
    provider: str,
    allow_http_loopback: bool = False,
) -> None:
    if url != url.strip() or any(ord(char) < 32 for char in url):
        raise ValueError(f"base_url contains whitespace/control characters (provider={provider})")
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        raise ValueError(f"base_url must not contain userinfo (provider={provider})")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"base_url missing hostname (provider={provider})")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError(f"base_url has an invalid port (provider={provider})") from exc
    if parsed.scheme != "https":
        if not (allow_http_loopback and parsed.scheme == "http" and host in LOOPBACK_HOSTS):
            raise ValueError(
                f"base_url must use https; http is allowed only for the explicit "
                f"local provider on {sorted(LOOPBACK_HOSTS)} (provider={provider})"
            )
    if parsed.query or parsed.fragment:
        raise ValueError(f"base_url must not contain query or fragment (provider={provider})")
    if allowed_hosts is not None:
        if host not in allowed_hosts:
            raise ValueError(
                f"provider={provider} refuses base_url host {host!r}; "
                f"allowed={sorted(allowed_hosts)}. "
                f"Use provider=custom with a separate credential env var for other hosts."
            )


def _as_enum(value: Any, enum_cls: type[Enum], field_name: str) -> Enum:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value.lower() if value.lower() in {e.value for e in enum_cls} else value)
        except ValueError as exc:
            allowed = ", ".join(e.value for e in enum_cls)
            raise ValueError(f"invalid {field_name}={value!r}; allowed: {allowed}") from exc
    raise TypeError(f"{field_name} must be {enum_cls.__name__} or str, got {type(value)}")
