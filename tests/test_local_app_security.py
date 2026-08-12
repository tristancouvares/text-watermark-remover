import pytest

from watermark_remover.local_app import is_allowed_local_host_header, local_provider_status


@pytest.mark.parametrize(
    "value",
    ["127.0.0.1:8080", "localhost:8080", "[::1]:8080"],
)
def test_local_ui_accepts_loopback_host_headers(value):
    assert is_allowed_local_host_header(value)


@pytest.mark.parametrize(
    "value",
    [
        "attacker.example",
        "localhost.attacker.example",
        "127.0.0.1.attacker.example",
        "[::1",
        "localhost:not-a-port",
    ],
)
def test_local_ui_rejects_rebinding_and_malformed_hosts(value):
    assert not is_allowed_local_host_header(value)


def test_status_probe_refuses_remote_url_before_network_access():
    with pytest.raises(ValueError, match="provider=local"):
        local_provider_status("https://example.com/v1", "model")
