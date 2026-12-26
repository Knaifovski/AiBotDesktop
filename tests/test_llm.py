"""Тесты LlmClient против локального OpenAI-совместимого мок-сервера (стриминг и ошибки)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_assistant.config import Config, ConfigBox
from voice_assistant.llm import LlmClient, LlmError


class _Handler(BaseHTTPRequestHandler):
    requests_seen: list[dict] = []

    def log_message(self, *args) -> None:  # noqa: D102, ANN002
        pass

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        auth = self.headers.get("Authorization", "")
        type(self).requests_seen.append({"auth": auth, "body": body, "path": self.path})
        if auth == "Bearer bad-key":
            self._json(401, {"error": {"message": "invalid api key", "type": "authentication_error"}})
            return
        if auth == "Bearer limited-key":
            self._json(429, {"error": {"message": "rate limited", "type": "rate_limit_error"}})
            return
        if auth == "Bearer broken-key":
            self._json(500, {"error": {"message": "server broke", "type": "server_error"}})
            return
        if not body.get("stream"):
            self._json(200, {"choices": [{"message": {"role": "assistant", "content": "без стрима"}}]})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["Привет", ", ", "мир!"]:
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture(scope="module")
def server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def make_client(server_url: str, api_key: str, **llm):
    cfg = Config.model_validate(
        {"llm": {"base_url": server_url, "api_key": api_key, "model": "test-model", "max_retries": 0, **llm}}
    )
    return LlmClient(ConfigBox(cfg).get)


MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "привет"}]


async def test_stream_delivers_deltas_and_sends_expected_request(server_url):
    _Handler.requests_seen.clear()
    client = make_client(server_url, "ok-key", max_tokens=123, temperature=0.5)
    parts = [d async for d in client.stream(MESSAGES)]
    assert "".join(parts) == "Привет, мир!"
    req = _Handler.requests_seen[-1]
    assert req["auth"] == "Bearer ok-key"
    assert req["path"].endswith("/chat/completions")
    assert req["body"]["model"] == "test-model"
    assert req["body"]["stream"] is True
    assert req["body"]["max_tokens"] == 123
    assert req["body"]["temperature"] == 0.5
    assert req["body"]["messages"] == MESSAGES


async def test_auth_error_mapped(server_url):
    client = make_client(server_url, "bad-key")
    with pytest.raises(LlmError) as ei:
        [d async for d in client.stream(MESSAGES)]
    assert ei.value.kind == "auth"


async def test_rate_limit_mapped(server_url):
    client = make_client(server_url, "limited-key")
    with pytest.raises(LlmError) as ei:
        [d async for d in client.stream(MESSAGES)]
    assert ei.value.kind == "rate_limit"


async def test_server_error_mapped_to_other(server_url):
    client = make_client(server_url, "broken-key")
    with pytest.raises(LlmError) as ei:
        [d async for d in client.stream(MESSAGES)]
    assert ei.value.kind == "other"
    assert "500" in ei.value.detail


async def test_missing_api_key_reported_as_auth(server_url, monkeypatch):
    monkeypatch.delenv("VA_TEST_MISSING_KEY", raising=False)
    cfg = Config.model_validate(
        {"llm": {"base_url": server_url, "api_key": "", "api_key_env": "VA_TEST_MISSING_KEY"}}
    )
    client = LlmClient(ConfigBox(cfg).get)
    with pytest.raises(LlmError) as ei:
        [d async for d in client.stream(MESSAGES)]
    assert ei.value.kind == "auth"
    assert "VA_TEST_MISSING_KEY" in ei.value.detail


async def test_network_error_mapped():
    cfg = Config.model_validate(
        {"llm": {"base_url": "http://127.0.0.1:9", "api_key": "k", "timeout_s": 1.0, "connect_timeout_s": 0.5, "max_retries": 0}}
    )
    client = LlmClient(ConfigBox(cfg).get)
    with pytest.raises(LlmError) as ei:
        [d async for d in client.stream(MESSAGES)]
    assert ei.value.kind == "network"
