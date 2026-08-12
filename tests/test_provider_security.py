"""Provider hostname locking and credential isolation."""

import pytest

from watermark_remover.config import Provider, RemoverConfig
from watermark_remover.client import LLMClient, ProviderKeyError


def test_xai_rejects_attacker_host():
    with pytest.raises(ValueError, match="refuses base_url host"):
        RemoverConfig(
            provider=Provider.XAI,
            base_url="https://attacker.example/v1",
            dry_run=True,
        )


def test_xai_rejects_subdomain_confusion():
    with pytest.raises(ValueError, match="refuses base_url host"):
        RemoverConfig(
            provider=Provider.XAI,
            base_url="https://api.x.ai.attacker.example/v1",
            dry_run=True,
        )


def test_xai_rejects_http():
    with pytest.raises(ValueError, match="https"):
        RemoverConfig(
            provider=Provider.XAI,
            base_url="http://api.x.ai/v1",
            dry_run=True,
        )


def test_xai_rejects_userinfo():
    secret = "example-value"
    with pytest.raises(ValueError, match="userinfo") as exc_info:
        RemoverConfig(
            provider=Provider.XAI,
            base_url=f"https://example-user:{secret}@api.x.ai/v1",
            dry_run=True,
        )
    assert secret not in str(exc_info.value)


def test_xai_allows_default_host():
    cfg = RemoverConfig(provider=Provider.XAI, dry_run=True)
    assert cfg.base_url == "https://api.x.ai/v1"
    assert cfg.api_key_env == "XAI_API_KEY"


def test_custom_cannot_use_xai_key_env():
    with pytest.raises(ValueError, match="reserved"):
        RemoverConfig(
            provider=Provider.CUSTOM,
            base_url="https://other.example/v1",
            api_key_env="XAI_API_KEY",
            dry_run=True,
        )


def test_custom_requires_https():
    with pytest.raises(ValueError, match="https"):
        RemoverConfig(
            provider=Provider.CUSTOM,
            base_url="http://other.example/v1",
            api_key_env="MY_CUSTOM_KEY",
            dry_run=True,
        )


def test_openai_key_not_used_for_xai(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-openai-key")
    cfg = RemoverConfig(provider=Provider.XAI, dry_run=False)
    with pytest.raises(ProviderKeyError):
        LLMClient(cfg)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:11434/v1",
        "https://localhost:11434/v1",
    ],
)
def test_local_accepts_exact_loopback(url):
    cfg = RemoverConfig(provider=Provider.LOCAL, base_url=url, dry_run=True)
    assert cfg.api_key_env is None


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/v1",
        "https://localhost.attacker.example/v1",
        "http://127.0.0.1.attacker.example/v1",
        "http://user:secret@localhost:11434/v1",
        "http://localhost:not-a-port/v1",
        " http://localhost:11434/v1",
    ],
)
def test_local_rejects_non_loopback_or_userinfo(url):
    with pytest.raises(ValueError):
        RemoverConfig(provider=Provider.LOCAL, base_url=url, dry_run=True)


def test_local_rejects_api_key_env():
    with pytest.raises(ValueError, match="does not accept"):
        RemoverConfig(
            provider=Provider.LOCAL,
            api_key_env="LOCAL_KEY",
            dry_run=True,
        )
