"""Loopback-only browser interface for the local provider."""

from __future__ import annotations

import json
import secrets
import threading
import urllib.error
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import urljoin, urlparse

from .config import PipelineMode, Provider, RemoverConfig
from .pipeline import WatermarkRemover

MAX_REQUEST_BYTES = 128_000
MAX_TEXT_CHARS = 50_000


def serve_local_app(
    *,
    base_url: str = "http://127.0.0.1:11434/v1",
    model: str = "llama3.2",
    port: int = 0,
    open_browser: bool = True,
) -> None:
    """Serve the browser UI on loopback until interrupted."""
    RemoverConfig(provider=Provider.LOCAL, base_url=base_url, model=model, dry_run=True)
    token = secrets.token_urlsafe(32)
    template = files("watermark_remover").joinpath("local_ui.html").read_text(encoding="utf-8")
    html = (
        template.replace("__CSRF_TOKEN__", json.dumps(token))
        .replace("__CSP_NONCE__", token)
        .replace("__DEFAULT_MODEL__", json.dumps(model))
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        server_version = "SignalShiftLocal/1"

        def version_string(self) -> str:
            return self.server_version

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Request paths can reveal workflow details. Keep the local server quiet.
            return

        def do_GET(self) -> None:  # noqa: N802
            if not self._valid_host():
                self._send_json(HTTPStatus.MISDIRECTED_REQUEST, {"error": "invalid host"})
                return
            if self.path == "/":
                self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return
            if self.path == "/api/status":
                self._send_json(HTTPStatus.OK, local_provider_status(base_url, model))
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._valid_host() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid local origin"})
                return
            if self.path != "/api/rewrite":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "JSON required"})
                return
            if not secrets.compare_digest(self.headers.get("X-Signal-Shift-Token", ""), token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid local session token"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length < 1 or length > MAX_REQUEST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                result = _rewrite_payload(payload, base_url=base_url, default_model=model)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 - never echo provider/document details
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {"error": f"Local model request failed ({type(exc).__name__}). Run 'watermark-remove doctor'."},
                )
                return
            self._send_json(HTTPStatus.OK, result)

        def _valid_host(self) -> bool:
            return is_allowed_local_host_header(self.headers.get("Host", ""))

        def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, data, "application/json; charset=utf-8")

        def _send_bytes(self, status: HTTPStatus, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'none'; script-src 'nonce-{token}'; style-src 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    address = f"http://127.0.0.1:{actual_port}/"
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(address)).start()
    print(f"Signal Shift is running locally at {address}")
    print("Your text stays between this computer and the configured loopback model server.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def local_provider_status(base_url: str, model: str) -> dict[str, Any]:
    """Probe the loopback OpenAI-compatible model endpoint without credentials."""
    RemoverConfig(provider=Provider.LOCAL, base_url=base_url, model=model, dry_run=True)
    endpoint = urljoin(base_url.rstrip("/") + "/", "models")
    try:
        with urllib.request.urlopen(endpoint, timeout=2) as response:  # noqa: S310 - validated by config
            payload = json.loads(response.read(MAX_REQUEST_BYTES))
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("invalid local model response")
        model_ids = [item.get("id") for item in payload["data"] if isinstance(item, dict)]
        model_available = any(
            value == model or (":" not in model and value.split(":", 1)[0] == model)
            for value in model_ids
            if isinstance(value, str)
        )
        return {
            "reachable": True,
            "model": model,
            "model_available": model_available,
            "models": [value for value in model_ids if isinstance(value, str)][:20],
        }
    except (OSError, ValueError, urllib.error.URLError):
        return {"reachable": False, "model": model, "model_available": False, "models": []}


def is_allowed_local_host_header(value: str) -> bool:
    """Reject DNS-rebinding/lookalike Host values before serving the local UI."""
    try:
        parsed = urlparse(f"//{value}")
        # Accessing hostname performs bracket/port validation.
        host = (parsed.hostname or "").lower()
        parsed.port
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _rewrite_payload(payload: Any, *, base_url: str, default_model: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request must be a JSON object")
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("paste some text first")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text is limited to {MAX_TEXT_CHARS:,} characters in local browser mode")
    model = payload.get("model", default_model)
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise ValueError("model must be a short non-empty string")
    mode_value = payload.get("mode", "heuristic")
    try:
        mode = PipelineMode(mode_value)
    except ValueError as exc:
        raise ValueError("mode must be heuristic or paper") from exc
    prompt = payload.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise ValueError("prompt must be text")
    if mode == PipelineMode.PAPER and not (prompt and prompt.strip()):
        raise ValueError("paper mode requires the original prompt")

    config = RemoverConfig(
        provider=Provider.LOCAL,
        base_url=base_url,
        model=model.strip(),
        mode=mode,
        context_prompt=prompt,
        require_fidelity=mode == PipelineMode.HEURISTIC,
        target_accepted_steps=2,
        max_proposals=8,
        max_tokens=4096,
    )
    result = WatermarkRemover(config).remove(text, prompt=prompt)
    return {
        "rewritten": result.rewritten,
        "changed": result.changed,
        "verification_status": result.verification_status.value,
        "accepted_transitions": result.accepted_transitions,
        "proposal_count": result.proposal_count,
        "stop_reason": result.stopped_reason,
    }
