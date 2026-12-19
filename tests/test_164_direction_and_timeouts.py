"""1.6.4: no false contradiction or support from a shared topic, and no endless wait for a provider."""

from types import SimpleNamespace

import httpx
import pytest

import who.engine.explainability_engine as ex_mod
import who.providers.anthropic_provider as anthropic_mod
import who.providers.gemini_provider as gemini_mod
from who.config import call_llm, settings
from who.engine.claim_verifier import compare, missing_predicate, verify_claim
from who.engine.explainability_engine import ExplainabilityEngine
from who.providers.gemini_provider import GeminiProvider

# ---------------------------------------------------------------- what is preferred, and to what


@pytest.mark.parametrize(
    ("claim", "sentence", "relation"),
    [
        ("Kısa metinleri uzun raporlara tercih eder", "Uzun raporları okumam, bunu herkes bilir.", "topical"),
        ("Uzun raporlara kısa metinleri tercih eder", "Uzun raporları okumam.", "topical"),
        ("Uzun raporları kısa notlara tercih eder", "Uzun raporları okumam.", "contradicting"),
        ("Prefers short notes to long reports", "I do not read long reports.", "topical"),
        ("Prefers long reports to short notes", "I do not read long reports.", "contradicting"),
        ("Prefers trains over planes", "I avoid planes.", "topical"),
        ("Prefers planes over trains", "I avoid planes.", "contradicting"),
        ("Prefers trains to planes", "I prefer trains to planes.", "aligned"),
        ("Prefers planes to trains", "I prefer trains to planes.", "contradicting"),
        ("Wants planes", "I prefer trains to planes.", "contradicting"),
        # This "to" compares nothing, and "kahve" only looks like a dative.
        ("Prefers talking to people", "I avoid people.", "contradicting"),
        ("Sabahları kahve tercih eder", "Sabahları kahve içmem.", "contradicting"),
    ],
)
def test_the_less_preferred_thing_is_not_wanted(claim, sentence, relation):
    assert compare(claim, sentence) == relation


@pytest.mark.parametrize(
    ("claim", "sentence", "relation"),
    [
        ("Does not keep customer addresses for a long time", "I delete customer addresses after ninety days.", "topical"),
        ("Does not delete customer addresses", "I delete customer addresses after ninety days.", "contradicting"),
        ("Uzun raporları dikkatle okur", "Uzun raporları okumam, bunu herkes bilir.", "contradicting"),
        ("Grants trust on goodwill", "Trust is never given on goodwill.", "contradicting"),
    ],
)
def test_a_negation_counts_only_for_the_verb_it_denies(claim, sentence, relation):
    assert compare(claim, sentence) == relation


# ---------------------------------------------------------------- the verb needs evidence too

ADDRESSES = "I delete customer addresses after ninety days."
ADRESLER = "Müşteri adreslerini doksan gün sonra silerim."


@pytest.mark.parametrize(
    ("text", "claim", "status", "details"),
    [
        (ADDRESSES, "Deletes customer addresses", "SUPPORTED", []),
        (ADDRESSES, "Sells customer addresses", "PARTIALLY_SUPPORTED", ["Sells"]),
        (ADDRESSES, "She sells customer addresses", "PARTIALLY_SUPPORTED", ["sells"]),
        (ADRESLER, "Müşteri adreslerini siler", "SUPPORTED", []),
        (ADRESLER, "Müşteri adreslerini satar", "PARTIALLY_SUPPORTED", ["satar"]),
    ],
)
def test_explain_does_not_support_another_verb(text, claim, status, details):
    dirs = settings.get_target_dirs("VerbUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{text}\n", encoding="utf-8")
    res = ExplainabilityEngine("VerbUser", dirs).explain_claim(claim)
    assert res["evidence_alignment_status"] == status
    assert res["unverified_details"] == details


def test_shared_verification_checks_the_verb():
    assert verify_claim("Sells customer addresses", [ADDRESSES])["status"] == "PARTIALLY_SUPPORTED"
    assert verify_claim("Deletes customer addresses", [ADDRESSES])["status"] == "SUPPORTED"


def test_a_final_turkish_negation_covers_the_joined_verb():
    sentence = "Bilet fiyatını yazın artırıp kışın düşürmüyoruz."
    assert missing_predicate("Bilet fiyatını yazın artırır", [sentence], "tr") == "artırır"
    assert missing_predicate("Bilet fiyatını yazın artırır", ["Bilet fiyatını yazın artırıp kışın düşürürüz."], "tr") is None


def test_stance_verbs_are_left_to_the_direction_check():
    assert missing_predicate("Requires independent audits", ["I insist on independent audits."], "en") is None


# ---------------------------------------------------------------- the meaning check on a supposed conflict


@pytest.mark.parametrize(
    ("answer", "status"),
    [({"verdict": "none"}, "TOPICAL_OVERLAP_ONLY"), (None, "CONTRADICTED_BY_CORPUS")],
)
def test_conflict_of_words_needs_a_conflict_of_meaning(monkeypatch, answer, status):
    dirs = settings.get_target_dirs("ConflictUser")
    (dirs.raw_data_dir / "a.md").write_text(
        "---\nauthorship_mode: self\n---\n\nI do not read long reports.\n", encoding="utf-8"
    )
    engine = ExplainabilityEngine("ConflictUser", dirs)
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: True)
    monkeypatch.setattr(ex_mod, "judge_parts", lambda *a: answer)
    assert engine.explain_claim("Reads long reports")["evidence_alignment_status"] == status


# ---------------------------------------------------------------- timeouts


@pytest.fixture
def silent_gemini(monkeypatch):
    """A Gemini provider whose server accepts every request and never answers."""
    requests = []

    def hang(**kwargs):
        requests.append(kwargs["model"])
        raise httpx.ReadTimeout("The read operation timed out")

    class _Rest:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, **kwargs):
            requests.append("rest")
            raise httpx.ReadTimeout(f"timed out: {url}")

    provider = GeminiProvider()
    monkeypatch.setattr(provider, "_get_api_key", lambda: "secret-key")
    models = SimpleNamespace(generate_content=hang, embed_content=hang)
    monkeypatch.setattr(provider, "_client", SimpleNamespace(models=models), raising=False)
    monkeypatch.setattr(gemini_mod.httpx, "Client", _Rest)
    monkeypatch.setattr(gemini_mod.time, "sleep", lambda s: None)
    monkeypatch.delenv("WHO_PROVIDER_TIMEOUT", raising=False)
    return provider, requests


@pytest.mark.parametrize("call", ["generate", "image", "embed"])
def test_gemini_gives_up_after_two_silent_requests(silent_gemini, call):
    if call != "embed":
        pytest.importorskip("google.genai")  # optional; without it the REST path below is used
    provider, requests = silent_gemini
    with pytest.raises(RuntimeError, match=r"did not answer within 30s.*WHO_PROVIDER_TIMEOUT") as err:
        if call == "generate":
            provider.generate("Hi")
        elif call == "image":
            provider.generate_with_image("Hi", b"x")
        else:
            provider.embed("Hi", allow_fallback=False)
    assert len(requests) == 2
    assert "secret-key" not in str(err.value)


def test_rest_path_is_bounded_and_keeps_the_key_secret(silent_gemini, monkeypatch):
    provider, requests = silent_gemini
    monkeypatch.setattr(provider, "_init_sdk", lambda: None)
    monkeypatch.setattr(provider, "_client", None)
    with pytest.raises(RuntimeError, match="did not answer") as err:
        provider.generate("Hi")
    assert requests == ["rest", "rest"]
    assert "secret-key" not in str(err.value) and err.value.__cause__ is None


def test_other_errors_still_try_the_next_model(silent_gemini, monkeypatch):
    pytest.importorskip("google.genai")
    provider, _ = silent_gemini
    answers = [RuntimeError("model not found"), httpx.ReadTimeout("slow"), SimpleNamespace(text="Hello")]

    def generate_content(**kwargs):
        step = answers.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(provider._client.models, "generate_content", generate_content)
    assert provider.generate("Hi") == "Hello"


def test_the_sdk_client_gets_the_time_limit(monkeypatch):
    genai = pytest.importorskip("google.genai")
    seen = []
    monkeypatch.setattr(genai, "Client", lambda **kwargs: seen.append(kwargs["http_options"].timeout))
    provider = GeminiProvider()
    monkeypatch.setattr(provider, "_get_api_key", lambda: "test-key")
    for value, expected in (("", 30_000), ("45", 45_000), ("2", 10_000), ("soon", 30_000)):
        monkeypatch.setenv("WHO_PROVIDER_TIMEOUT", value)
        provider._init_sdk()
        assert seen[-1] == expected


def test_claude_uses_the_same_setting(monkeypatch):
    seen = []
    monkeypatch.setitem(__import__("sys").modules, "anthropic", SimpleNamespace(Anthropic=lambda **k: seen.append(k)))
    provider = anthropic_mod.AnthropicProvider()
    monkeypatch.delenv("WHO_PROVIDER_TIMEOUT", raising=False)
    provider._make_client()
    monkeypatch.setenv("WHO_PROVIDER_TIMEOUT", "20")
    provider._make_client()
    assert [(k["timeout"], k["max_retries"]) for k in seen] == [(180.0, 1), (20.0, 1)]


def test_the_reason_reaches_the_user(silent_gemini, monkeypatch):
    import who.config as cfg

    pytest.importorskip("google.genai")
    provider, _ = silent_gemini
    original = cfg.provider_manager.get_provider
    monkeypatch.setattr(cfg.provider_manager, "get_provider", lambda p=None: original(p) if p == "offline" else provider)
    monkeypatch.delenv("WHO_STRICT_PROVIDER", raising=False)
    assert "did not answer within 30s" in call_llm("Who are you?")
