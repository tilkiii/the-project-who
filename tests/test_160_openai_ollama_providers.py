"""1.6.0: OpenAI and Ollama provider behaviour, tested with a fake HTTP transport (no network)."""

import json

import httpx
import pytest

import who.providers.openai_provider as mod
from who.providers.manager import ProviderManager

OK = {"choices": [{"message": {"content": "hello"}}]}


@pytest.fixture
def http(monkeypatch):
    """Queue of responses (or exceptions); records every request."""
    queue, seen = [], []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content or b"{}"), dict(request.headers)))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body, *headers = item
        return httpx.Response(status, json=body, headers=headers[0] if headers else None)

    real = httpx.Client
    monkeypatch.setattr(mod.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(handler), timeout=k.get("timeout")))
    monkeypatch.setattr(mod.time, "sleep", lambda s: seen.append(("sleep", s, {})))
    return queue, seen


@pytest.fixture
def openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-value")
    return ProviderManager().providers["openai"]


@pytest.fixture
def ollama():
    return ProviderManager().providers["ollama"]


def test_openai_request(http, openai):
    http[0].append((200, OK))
    assert openai.generate("hi", system_prompt="sys") == "hello"
    url, body, headers = http[1][0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert headers["authorization"] == "Bearer sk-test-value"


def test_openai_models_that_reject_max_tokens_and_temperature(http, openai):
    http[0].extend([
        (400, {"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}}),
        (400, {"error": {"message": "Unsupported value: 'temperature' does not support 0.2."}}),
        (200, OK),
    ])
    assert openai.generate("hi", max_tokens=50) == "hello"
    final = http[1][-1][1]
    assert final["max_completion_tokens"] == 50
    assert "max_tokens" not in final and "temperature" not in final


def test_rate_limit_is_retried_and_wait_is_bounded(http, openai):
    http[0].extend([(429, {}, {"retry-after": "3600"}), (503, {}), (200, OK)])
    assert openai.generate("hi") == "hello"
    waits = [s for name, s, _ in http[1] if name == "sleep"]
    assert len(waits) == 2 and max(waits) <= 20


def test_retries_end(http, openai):
    http[0].extend([(429, {"error": {"message": "quota"}})] * 3)
    with pytest.raises(RuntimeError, match="Rate limit or quota"):
        openai.generate("hi")


def test_errors_are_clear_and_never_contain_the_key(http, openai):
    http[0].append((401, {"error": {"message": "Incorrect API key provided: sk-test-value or sk-te***ue"}}))
    with pytest.raises(RuntimeError) as err:
        openai.generate("hi")
    assert "OPENAI_API_KEY" in str(err.value)
    assert "sk-te" not in str(err.value)


def test_ollama_needs_no_key_and_uses_the_local_server(http, ollama):
    http[0].append((200, OK))
    assert ollama.generate("hi") == "hello"
    url, _, headers = http[1][0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in headers


def test_ollama_errors_say_what_to_do(http, ollama):
    http[0].extend([(404, {"error": {"message": "model not found"}}), httpx.ConnectError("refused")])
    with pytest.raises(RuntimeError, match="ollama pull llama3.2"):
        ollama.generate("hi")
    with pytest.raises(RuntimeError, match="ollama serve"):
        ollama.generate("hi")


def test_embeddings(http, ollama):
    http[0].append((200, {"data": [{"embedding": [0.1, 0.2]}]}))
    assert ollama.embed("text") == [0.1, 0.2]
    assert http[1][0][0].endswith("/v1/embeddings")


def test_local_timeout_is_longer_and_configurable(monkeypatch, openai, ollama):
    assert ollama._timeout() > openai._timeout()
    monkeypatch.setenv("WHO_PROVIDER_TIMEOUT", "12")
    assert ollama._timeout() == 12
    monkeypatch.setenv("WHO_PROVIDER_TIMEOUT", "soon")
    assert ollama._timeout() == 300


def test_unreachable_local_provider_never_switches_to_the_cloud(http, monkeypatch):
    """A user who picked Ollama expects the corpus to stay on this machine."""
    monkeypatch.setenv("WHO_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-value")
    http[0].append(httpx.ConnectError("refused"))
    assert ProviderManager().detect_active_provider().provider_id == "offline"
