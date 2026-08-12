"""LLM client with explicit provider/key coupling (no cross-provider fallback)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from .config import Provider, RemoverConfig


class ProviderKeyError(EnvironmentError):
    """Raised when the configured provider's credential is missing or mismatched."""


class ProviderRequestError(RuntimeError):
    """Provider request failed; message deliberately excludes response content."""


@dataclass(frozen=True)
class UsageSnapshot:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __sub__(self, other: UsageSnapshot) -> UsageSnapshot:
        return UsageSnapshot(
            requests=self.requests - other.requests,
            input_tokens=self.input_tokens - other.input_tokens,
            output_tokens=self.output_tokens - other.output_tokens,
        )

    def estimated_cost_usd(
        self,
        *,
        input_per_million: float = 0.0,
        output_per_million: float = 0.0,
    ) -> float:
        return (
            self.input_tokens * input_per_million
            + self.output_tokens * output_per_million
        ) / 1_000_000


class LLMClient:
    """OpenAI-compatible chat client bound to a single provider config."""

    def __init__(self, config: RemoverConfig, api_key: str | None = None) -> None:
        self.config = config
        self._key = self._resolve_key(config, api_key)
        self._client: OpenAI | None = None
        self._requests = 0
        self._input_tokens = 0
        self._output_tokens = 0
        if not config.dry_run:
            assert config.base_url is not None
            if config.provider != Provider.LOCAL:
                assert self._key is not None
                self._client = OpenAI(
                    api_key=self._key,
                    base_url=config.base_url,
                    timeout=config.request_timeout_seconds,
                    max_retries=config.max_api_retries,
                )

    @staticmethod
    def _resolve_key(config: RemoverConfig, api_key: str | None) -> str | None:
        if config.dry_run:
            return "dry-run"
        if config.provider == Provider.LOCAL:
            if api_key is not None:
                raise ProviderKeyError(
                    "provider=local does not accept an API key; use provider=custom "
                    "with HTTPS for authenticated remote endpoints"
                )
            return None
        if api_key is not None:
            return api_key
        env_name = config.api_key_env
        if not env_name:
            raise ProviderKeyError("api_key_env is not set on RemoverConfig")
        key = os.environ.get(env_name)
        if not key:
            # Explicitly do NOT fall back to OPENAI_API_KEY for xAI/custom.
            raise ProviderKeyError(
                f"Missing API key for provider={config.provider.value}. "
                f"Set {env_name} in the environment or .env. "
                f"No other credential env vars are accepted for this provider "
                "(refusing to send a foreign credential to the configured endpoint)."
            )
        return key

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        if self.config.dry_run:
            return self._dry_run_complete(system=system, user=user)

        try:
            request: dict[str, Any] = dict(
                model=model or self.config.model,
                temperature=temperature if temperature is not None else self.config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            if self.config.seed is not None:
                request["seed"] = self.config.seed
            response = self._create_chat_completion(request)
        except Exception as exc:  # noqa: BLE001 — redact provider response bodies
            _raise_provider_error(self.config, exc)
        content = _response_content(response)
        self._record_usage(response)
        if not content:
            raise RuntimeError("Model returned empty content.")
        return content.strip()

    def complete_structured(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        schema_name: str = "result",
        temperature: float = 0.1,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Request JSON matching ``json_schema``; parse and return a dict.

        Uses OpenAI-compatible ``response_format`` json_schema (xAI structured
        outputs). On API/schema failure, raises — callers must fail closed.
        """
        if self.config.dry_run:
            return self._dry_run_structured(system=system, user=user, schema_name=schema_name)

        # Prefer chat.completions with response_format for broad compatibility.
        try:
            request = dict(
                model=model or self.config.model,
                temperature=temperature,
                max_tokens=min(2048, self.config.max_tokens),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": json_schema,
                        "strict": True,
                    },
                },
            )
            if self.config.seed is not None:
                request["seed"] = self.config.seed
            response = self._create_chat_completion(request)
        except Exception as exc:  # noqa: BLE001 — redact provider response bodies
            _raise_provider_error(self.config, exc)
        content = _response_content(response)
        self._record_usage(response)
        if not content:
            raise RuntimeError("Structured output returned empty content.")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            error = RuntimeError("Structured output was not valid JSON")
            if self.config.retain_sensitive_error_details:
                raise error from exc
            raise error from None
        if not isinstance(data, dict):
            raise RuntimeError("Structured output root must be an object.")
        return data

    def usage_snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(self._requests, self._input_tokens, self._output_tokens)

    def _create_chat_completion(self, request: dict[str, Any]) -> Any:
        if self.config.provider == Provider.LOCAL:
            return self._local_chat_completion(request)
        assert self._client is not None
        return self._client.chat.completions.create(**request)

    def _local_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to a validated loopback endpoint without an Authorization header."""
        assert self.config.base_url is not None
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        encoded = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "SignalShiftLocal/0.4",
            },
            method="POST",
        )
        attempts = self.config.max_api_retries + 1
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.config.request_timeout_seconds,
                ) as response:
                    raw = response.read(16_000_001)
                if len(raw) > 16_000_000:
                    raise RuntimeError("Local model response exceeded 16 MB")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise RuntimeError("Local model response root must be an object")
                return data
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if attempt + 1 >= attempts or not retryable:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt + 1 >= attempts:
                    raise
            if attempt + 1 < attempts:
                time.sleep(min(0.25 * (2**attempt), 2.0))
        raise RuntimeError("Local model request exhausted retries")

    def _record_usage(self, response: Any) -> None:
        self._requests += 1
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        if usage is None:
            return
        if isinstance(usage, dict):
            self._input_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self._output_tokens += int(usage.get("completion_tokens", 0) or 0)
        else:
            self._input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self._output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def _dry_run_complete(self, *, system: str, user: str) -> str:
        if "span" in system.lower() or "MASK" in user or "<<<BEGIN_SPAN_DATA>>>" in user:
            # Span infill: return a short synonym-ish replacement
            return "altered local phrasing here"
        text = _extract_core_payload(user)
        sentences = [s.strip() for s in _split_sentences(text) if s.strip()]
        if len(sentences) > 1:
            sentences = list(reversed(sentences))
        rewritten = " ".join(sentences)
        rewritten = (
            rewritten.replace(" is ", " remains ")
            .replace(" are ", " remain ")
            .replace(" the ", " a ")
            .replace(" The ", " A ")
            .replace(" and ", " plus ")
            .replace(" with ", " alongside ")
        )
        if rewritten == text:
            rewritten = text + " (rephrased)"
        return rewritten

    def _dry_run_structured(
        self, *, system: str, user: str, schema_name: str
    ) -> dict[str, Any]:
        # Heuristic: if candidate identical to a framed source, low meaning change.
        if "prompt_fitness" in schema_name or "prompt" in system.lower():
            return {
                "prompt_fitness": 0.9,
                "fluency_score": 0.88,
                "notes": "dry-run prompt quality",
            }
        return {
            "meaning_score": 0.9,
            "fluency_score": 0.88,
            "notes": "dry-run fidelity",
        }


def load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _extract_core_payload(user: str) -> str:
    import re

    for marker in (
        "<<<BEGIN_CORE_DATA>>>",
        "<<<BEGIN_TEXT_DATA>>>",
        "TEXT:\n",
        "CORE:\n",
    ):
        if marker in user:
            text = user.split(marker, 1)[1]
            for end in (
                "<<<END_CORE_DATA>>>",
                "<<<END_TEXT_DATA>>>",
                "\n\nRewrite",
                "\n\nReturn only",
            ):
                if end in text:
                    text = text.split(end, 1)[0]
            return text.strip()
    return user.strip()


def _split_sentences(text: str) -> list[str]:
    import re

    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return parts if parts else [text]


def _safe_provider_error(exc: Exception) -> str:
    """Describe a provider failure without copying its response or request body."""
    message = f"Provider request failed ({type(exc).__name__}"
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(status, int):
        message += f", HTTP {status}"
    return message + ")"


def _raise_provider_error(config: RemoverConfig, exc: Exception) -> None:
    error = ProviderRequestError(_safe_provider_error(exc))
    if config.retain_sensitive_error_details:
        raise error from exc
    raise error from None


def _response_content(response: Any) -> str | None:
    if isinstance(response, dict):
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("Model response did not contain choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Model response did not contain a message")
        content = message.get("content")
        return content if isinstance(content, str) else None
    return response.choices[0].message.content
