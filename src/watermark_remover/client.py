"""LLM client with explicit provider/key coupling (no cross-provider fallback)."""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from .config import RemoverConfig


class ProviderKeyError(EnvironmentError):
    """Raised when the configured provider's credential is missing or mismatched."""


class ProviderRequestError(RuntimeError):
    """Provider request failed; message deliberately excludes response content."""


class LLMClient:
    """OpenAI-compatible chat client bound to a single provider config."""

    def __init__(self, config: RemoverConfig, api_key: str | None = None) -> None:
        self.config = config
        self._key = self._resolve_key(config, api_key)
        self._client: OpenAI | None = None
        if not config.dry_run:
            assert config.base_url is not None
            self._client = OpenAI(api_key=self._key, base_url=config.base_url)

    @staticmethod
    def _resolve_key(config: RemoverConfig, api_key: str | None) -> str:
        if config.dry_run:
            return "dry-run"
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

        assert self._client is not None
        try:
            response = self._client.chat.completions.create(
                model=model or self.config.model,
                temperature=temperature if temperature is not None else self.config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:  # noqa: BLE001 — redact provider response bodies
            _raise_provider_error(self.config, exc)
        content = response.choices[0].message.content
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

        assert self._client is not None
        # Prefer chat.completions with response_format for broad compatibility.
        try:
            response = self._client.chat.completions.create(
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
        except Exception as exc:  # noqa: BLE001 — redact provider response bodies
            _raise_provider_error(self.config, exc)
        content = response.choices[0].message.content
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
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        message += f", HTTP {status}"
    return message + ")"


def _raise_provider_error(config: RemoverConfig, exc: Exception) -> None:
    error = ProviderRequestError(_safe_provider_error(exc))
    if config.retain_sensitive_error_details:
        raise error from exc
    raise error from None
