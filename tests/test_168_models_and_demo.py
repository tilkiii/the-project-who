"""Current model names, unfinished answers, and the demo profile."""

from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import who.providers.gemini_provider as gemini
from who.cli import app
from who.config import DEMO_PROFILE_DIR, settings
from who.providers.manager import provider_manager
from who.providers.openai_provider import OpenAICompatibleProvider


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini, "_working_models", {})
    monkeypatch.setattr(gemini.GeminiProvider, "_init_sdk", lambda self: None)
    return gemini.GeminiProvider()


def _rest(monkeypatch, answer):
    """Answer REST calls with `answer(model)`: a status code, or (text, finishReason)."""
    calls = []

    def post(self, url, json=None, **_):
        model = url.split("/models/")[1].split(":")[0]
        calls.append((model, json["generationConfig"]))
        result = answer(model)
        request = httpx.Request("POST", url)
        if isinstance(result, int):
            return httpx.Response(result, json={}, request=request)
        candidate = {"content": {"parts": [{"text": result[0]}]}, "finishReason": result[1]}
        return httpx.Response(200, json={"candidates": [candidate]}, request=request)

    monkeypatch.setattr(httpx.Client, "post", post)
    return calls


def test_new_models_get_no_temperature_and_room_to_think(provider, monkeypatch):
    calls = _rest(monkeypatch, lambda model: ("ok", "STOP"))
    assert provider.generate("q", max_tokens=512) == "ok"
    assert provider.generate("q", model="gemini-flash-latest", max_tokens=512) == "ok"
    assert provider.generate("q", model="gemini-2.5-flash-lite", temperature=0.1, max_tokens=512) == "ok"
    assert [m for m, _ in calls] == ["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-2.5-flash-lite"]
    assert calls[0][1] == calls[1][1] == {"maxOutputTokens": 512 + gemini._THINKING_HEADROOM}
    assert calls[2][1] == {"maxOutputTokens": 512, "temperature": 0.1}


def test_a_closed_model_is_tried_only_once(provider, monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-closed")
    calls = _rest(monkeypatch, lambda model: 404 if model == "gemini-closed" else ("ok", "STOP"))
    provider.generate("q")
    provider.generate("q")
    assert [m for m, _ in calls] == ["gemini-closed", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_model_is_asked_again_next_time(provider, monkeypatch, status):
    calls = _rest(monkeypatch, lambda model: status if model == "gemini-3.5-flash-lite" else ("ok", "STOP"))
    provider.generate("q")
    provider.generate("q")
    assert [m for m, _ in calls].count("gemini-3.5-flash-lite") == 2


def test_an_unfinished_answer_is_a_failed_call(provider, monkeypatch):
    calls = _rest(monkeypatch, lambda model: ("The claim is", "MAX_TOKENS"))
    with pytest.raises(RuntimeError, match="output limit"):
        provider.generate("q")
    with pytest.raises(RuntimeError, match="output limit"):
        provider.generate_with_image("q", b"png")
    assert len(calls) == 2


def test_the_sdk_path_follows_the_same_rules(provider):
    pytest.importorskip("google.genai")
    seen, reason = [], ["STOP"]

    def generate_content(model, contents, config):
        seen.append((config.temperature, config.max_output_tokens))
        return SimpleNamespace(text="ok", candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=reason[0]))])

    provider._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert provider.generate("q", max_tokens=100) == "ok"
    assert seen == [(None, 100 + gemini._THINKING_HEADROOM)]
    reason[0] = "MAX_TOKENS"
    with pytest.raises(RuntimeError, match="output limit"):
        provider.generate("q")


def test_only_openai_gets_reasoning_effort(monkeypatch):
    sent = []
    monkeypatch.setattr(
        OpenAICompatibleProvider, "_post", lambda self, url, payload, headers: sent.append(payload) or {}
    )
    monkeypatch.setattr(OpenAICompatibleProvider, "_get_api_key", lambda self: "test-key")
    for name in ("OPENAI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    provider_manager.providers["openai"].generate("q")
    provider_manager.providers["openai"].generate("q", model="gpt-4o-mini")
    provider_manager.providers["groq"].generate("q", model="gpt-6-luna")
    assert [p.get("reasoning_effort") for p in sent] == ["none", None, None]
    payload = dict(sent[0])
    assert OpenAICompatibleProvider._adapt_payload(payload, "Unknown parameter: 'reasoning_effort'.")
    assert "reasoning_effort" not in payload and "temperature" in payload


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_demo_adds_the_profile_and_leaves_an_existing_one_alone():
    runner, target = CliRunner(), settings.profiles_dir / "target_x"
    assert runner.invoke(app, ["demo"]).exit_code == 0
    assert _files(target) == _files(DEMO_PROFILE_DIR)
    summary = target / "vault" / "mindset_summary.md"
    summary.write_text("changed", encoding="utf-8")
    assert "nothing was changed" in runner.invoke(app, ["demo"]).output
    assert summary.read_text(encoding="utf-8") == "changed"
    assert runner.invoke(app, ["demo", "--force"]).exit_code == 0
    assert _files(target) == _files(DEMO_PROFILE_DIR)


def test_demo_does_not_overwrite_someone_elses_profile():
    folder = settings.profiles_dir / "target_x"
    folder.mkdir(parents=True)
    (folder / "profile_meta.json").write_text('{"canonical_name": "Target-X"}', encoding="utf-8")
    result = CliRunner().invoke(app, ["demo", "--force"])
    assert result.exit_code == 1
    assert [p.name for p in folder.iterdir()] == ["profile_meta.json"]
