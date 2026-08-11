"""Provider/key coupling and privacy-safe client failures."""

from types import SimpleNamespace

import pytest

from watermark_remover.client import LLMClient, ProviderKeyError, ProviderRequestError
from watermark_remover.config import Provider, RemoverConfig


def test_xai_refuses_openai_key_only(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-openai-key")
    cfg = RemoverConfig(provider=Provider.XAI, dry_run=False)
    with pytest.raises(ProviderKeyError) as ei:
        LLMClient(cfg)
    assert "OPENAI" not in str(ei.value) or "foreign" in str(ei.value).lower() or "XAI_API_KEY" in str(
        ei.value
    )
    assert "XAI_API_KEY" in str(ei.value)


def test_custom_requires_own_env(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-openai-key")
    with pytest.raises(ValueError):
        RemoverConfig(provider=Provider.CUSTOM)  # missing base_url/env

    cfg = RemoverConfig(
        provider=Provider.CUSTOM,
        base_url="https://example.invalid/v1",
        api_key_env="MY_KEY",
        dry_run=False,
    )
    with pytest.raises(ProviderKeyError):
        LLMClient(cfg)


def test_dry_run_no_key_needed(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = RemoverConfig(dry_run=True)
    client = LLMClient(cfg)
    assert client.complete(system="rewrite", user="TEXT:\nhello")


def test_malformed_structured_output_does_not_echo_content(monkeypatch):
    secret = "TOP SECRET document content"
    monkeypatch.setenv("XAI_API_KEY", "not-a-real-xai-key")
    client = LLMClient(RemoverConfig(dry_run=False))
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=secret))]
    )
    client._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    with pytest.raises(RuntimeError) as exc_info:
        client.complete_structured(
            system="judge",
            user=secret,
            json_schema={"type": "object"},
        )
    assert secret not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_provider_error_does_not_echo_response_body(monkeypatch):
    secret = "TOP SECRET provider response body"

    class UpstreamError(Exception):
        status_code = 503

    def fail(**kwargs):
        raise UpstreamError(secret)

    monkeypatch.setenv("XAI_API_KEY", "not-a-real-xai-key")
    client = LLMClient(RemoverConfig(dry_run=False))
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fail))
    )

    with pytest.raises(ProviderRequestError) as exc_info:
        client.complete(system="rewrite", user=secret)
    assert secret not in str(exc_info.value)
    assert "HTTP 503" in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_sensitive_provider_cause_requires_explicit_opt_in(monkeypatch):
    secret = "TOP SECRET provider response body"

    class UpstreamError(Exception):
        pass

    def fail(**kwargs):
        raise UpstreamError(secret)

    monkeypatch.setenv("XAI_API_KEY", "not-a-real-xai-key")
    cfg = RemoverConfig(dry_run=False, retain_sensitive_error_details=True)
    client = LLMClient(cfg)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fail))
    )

    with pytest.raises(ProviderRequestError) as exc_info:
        client.complete(system="rewrite", user=secret)
    assert isinstance(exc_info.value.__cause__, UpstreamError)
    assert secret in str(exc_info.value.__cause__)
