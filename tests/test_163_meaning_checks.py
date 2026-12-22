"""1.6.3: one embedding model per index, meaning-level evidence in `explain`, and honest labels in `ask`."""

import json
from types import SimpleNamespace

import pytest

import who.engine.meaning_check as meaning
import who.engine.oracle as oracle_mod
import who.providers.gemini_provider as gemini_mod
import who.utils.translation as translation
import who.vault.vector_embedder as vector
from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.providers.gemini_provider import GeminiProvider
from who.utils.abstention import is_abstaining_answer
from who.vault.vector_embedder import EmbeddingUnavailableError, VectorEmbedder

NEAR_MISS = "After each near miss we publish what went wrong on the pier board, with the date."
MUSIC = "Tourists ask for music on deck. The answer is no, and I will not sell this silence."


# ---------------------------------------------------------------- one embedding model per index


class _ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


@pytest.fixture
def gemini(monkeypatch):
    """A Gemini provider whose SDK is a fake; `script` holds an error or a vector for each call."""
    provider = GeminiProvider()
    script, models, waits = [], [], []

    def embed_content(model, contents):
        models.append(model)
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(embeddings=[SimpleNamespace(values=step)])

    monkeypatch.setattr(provider, "_get_api_key", lambda: "test-key")
    monkeypatch.setattr(provider, "_client", SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)), raising=False)
    monkeypatch.setattr(gemini_mod.time, "sleep", waits.append)
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)
    return provider, script, models, waits


def test_passing_error_is_retried_with_the_same_model(gemini):
    provider, script, models, waits = gemini
    script += [_ApiError(503), _ApiError(429), [0.1, 0.2]]
    assert provider.embed("text", allow_fallback=False) == [0.1, 0.2]
    assert models == ["gemini-embedding-001"] * 3
    assert len(waits) == 2
    assert provider.last_embed_model == "gemini-embedding-001"


def test_lasting_error_never_switches_to_another_model(gemini):
    provider, script, models, _ = gemini
    script += [_ApiError(503)] * 3
    with pytest.raises(RuntimeError, match="gemini-embedding-001"):
        provider.embed("text", allow_fallback=False)
    assert set(models) == {"gemini-embedding-001"}

    script += [_ApiError(503)] * 3
    assert len(provider.embed("text")) == 128
    assert provider.last_embed_was_fallback is True


def test_wrong_key_is_not_retried(gemini):
    provider, script, models, waits = gemini
    script += [_ApiError(403)]
    with pytest.raises(RuntimeError):
        provider.embed("text", allow_fallback=False)
    assert len(models) == 1 and not waits


@pytest.fixture
def switching_provider(monkeypatch):
    """A provider that answers the second call with another model of the same vector size."""
    provider = SimpleNamespace(display_name="Fake Cloud", last_embed_was_fallback=False, last_embed_model="model-a", calls=0)

    def embed(text):
        provider.calls += 1
        provider.last_embed_model = "model-b" if provider.calls == 2 else "model-a"
        return [0.1, 0.2, 0.3]

    from who.providers.manager import provider_manager

    monkeypatch.setattr(provider_manager, "get_provider", lambda *a, **k: provider)
    monkeypatch.setattr(vector, "get_embedding", embed)
    monkeypatch.setattr(vector, "active_embedding_model", lambda: "model-a")
    return provider


DOCS = [{"file_name": f"{n}.md", "content": f"I require audit number {n} before any deal."} for n in range(3)]


def test_two_models_never_share_an_index(tmp_path, switching_provider):
    ve = VectorEmbedder("Mixed", chroma_dir=tmp_path / "chroma")
    with pytest.raises(EmbeddingUnavailableError, match="model-a, model-b"):
        ve.add_documents(DOCS, replace=True, require_provider_embeddings=True)
    assert not (tmp_path / "chroma" / "vector_index_meta.json").exists()


def test_without_the_strict_flag_the_whole_index_is_offline(tmp_path, switching_provider):
    ve = VectorEmbedder("Mixed", chroma_dir=tmp_path / "chroma")
    ve.add_documents(DOCS, replace=True)
    assert ve.index_meta["embedding_model"] == vector.HASH_MODEL
    assert {len(c["embedding"]) for c in ve.local_chunks} == {128}


def test_adding_with_another_model_is_refused(tmp_path, switching_provider):
    ve = VectorEmbedder("Mixed", chroma_dir=tmp_path / "chroma")
    switching_provider.calls = 10
    ve.add_documents(DOCS[:1], replace=True)
    ve.index_meta["embedding_model"] = "model-old"
    with pytest.raises(EmbeddingUnavailableError, match="model-old"):
        ve.add_documents(DOCS[1:])
    assert len(ve.local_chunks) == 1


# ---------------------------------------------------------------- explain: meaning check


@pytest.fixture
def judge(monkeypatch):
    """Pretend that a provider answers the meaning check; `replies` are its answers in order."""
    prompts, replies = [], []

    def fake_llm(prompt, **kwargs):
        prompts.append(prompt)
        reply = replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(meaning, "settings", SimpleNamespace(active_provider="fake"))
    monkeypatch.setattr(meaning, "call_llm", fake_llm)
    return prompts, replies


def _found(verdict="supports", quote=NEAR_MISS):
    return {"verdict": verdict, "passage": 1, "quote": quote}


def test_support_needs_a_real_quote_and_a_second_yes(judge):
    prompts, replies = judge
    replies += [_found(), {"verdict": "true"}]
    res = meaning.judge_claim("Publicly discloses safety incidents", [MUSIC, NEAR_MISS])
    assert res == {"verdict": "supports", "index": 1, "quote": NEAR_MISS, "details": []}
    assert MUSIC not in prompts[1]


@pytest.mark.parametrize(
    "replies",
    [
        [_found(quote="We always publish every incident in the newspaper.")],  # invented
        [_found(quote="publish")],  # too short to show anything
        [_found(), {"verdict": "unclear"}],
        [_found(), {"verdict": "false"}],
        [_found(), "no json"],
        ["(Offline fallback: the configured provider failed)"],
        ["[1, 2]"],
    ],
)
def test_anything_less_shows_nothing(judge, replies):
    judge[1].extend(replies)
    assert meaning.judge_claim("Publicly discloses safety incidents", [NEAR_MISS]) is None


def test_the_provider_may_say_that_nothing_settles_it(judge):
    judge[1].append({"verdict": "none", "quote": ""})
    assert meaning.judge_claim("Publicly discloses safety incidents", [NEAR_MISS]) == {"verdict": "none"}


def test_the_word_check_can_veto_the_provider(judge):
    quote = "I reject unilateral contract revisions without reciprocal safeguards."
    judge[1].extend([_found(quote=quote), {"verdict": "true"}])
    assert meaning.judge_claim("Accepts unilateral contract revisions", [quote]) is None


def test_numbers_names_and_only_must_be_in_the_quote():
    assert meaning.missing_details("Only publishes 12 incidents in Paris", NEAR_MISS) == ["Only", "12", "Paris"]
    assert meaning.missing_details("Yalnızca rüzgarların adını verir", "Only winds give our boats a name.") == []


def test_offline_never_asks(monkeypatch):
    monkeypatch.setattr(meaning, "call_llm", lambda *a, **k: pytest.fail("no call offline"))
    assert meaning.judge_claim("Publicly discloses safety incidents", [NEAR_MISS]) is None
    assert meaning.check_answer("q", "a", [NEAR_MISS]) is None


@pytest.fixture
def engine(monkeypatch):
    dirs = settings.get_target_dirs("MeaningUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{NEAR_MISS}\n\n{MUSIC}\n", encoding="utf-8")
    eng = ExplainabilityEngine("MeaningUser", dirs)
    hit = {"text": NEAR_MISS, "metadata": {"source_id": "a.md"}, "similarity_score": 0.7}
    monkeypatch.setattr(eng.vector_store, "search_similar", lambda *a, **k: [hit])
    return eng


CLAIM = "Publicly discloses safety incidents"


def test_explain_uses_the_meaning_when_words_find_nothing(engine, judge, monkeypatch):
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: True)
    judge[1].extend([_found(), {"verdict": "true"}])
    res = engine.explain_claim(CLAIM)
    assert res["evidence_alignment_status"] == "SUPPORTED"
    assert res["evidence_check"] == "meaning" and res["deciding_quote"] == NEAR_MISS
    assert res["primary_quotes"] == [NEAR_MISS]

    judge[1].extend([_found("contradicts"), {"verdict": "false"}])
    res = engine.explain_claim("Hides safety incidents")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    assert res["confidence_score"] <= 0.15


def test_the_two_checks_disagree(engine, judge, monkeypatch):
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: True)

    def words_say(status):
        result = {"status": status, "aligned_quotes_count": 0, "contradicting_quotes_count": 1, "relevant_quote_indices": [0]}
        monkeypatch.setattr(engine, "_assess_claims", lambda *a, **k: dict(result))

    words_say("CONTRADICTED_BY_CORPUS")
    judge[1].extend([_found(), {"verdict": "true"}])
    assert engine.explain_claim(CLAIM)["evidence_alignment_status"] == "CONTESTED"

    words_say("PARTIALLY_SUPPORTED")
    judge[1].extend([_found("contradicts"), {"verdict": "false"}])
    assert engine.explain_claim("Hides safety incidents")["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"


def test_missing_detail_makes_it_partial(engine, judge, monkeypatch):
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: True)
    judge[1].extend([_found(), {"verdict": "true"}])
    res = engine.explain_claim("Publicly discloses 40 safety incidents")
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert res["unverified_details"] == ["40"]


def test_passages_stay_here_unless_the_provider_already_has_them(engine, judge, monkeypatch):
    import who.engine.explainability_engine as ex_mod

    monkeypatch.setattr(ex_mod, "active_embedding_model", lambda: "cloud-embed")
    monkeypatch.setattr(ex_mod, "embeddings_leave_this_computer", lambda: True)
    engine.vector_store.index_meta = {"embedding_model": vector.HASH_MODEL}
    res = engine.explain_claim(CLAIM)
    assert judge[0] == []
    assert res["evidence_alignment_status"] in ("UNSUPPORTED", "TOPICAL_OVERLAP_ONLY")
    assert res["evidence_check"] == "words"

    engine.vector_store.index_meta = {"embedding_model": "cloud-embed"}
    assert engine._passages_may_be_sent()


def test_mixed_corpus_is_checked_in_both_languages(monkeypatch):
    dirs = settings.get_target_dirs("BothLangs")
    (dirs.raw_data_dir / "a.md").write_text(
        "---\nauthorship_mode: self\n---\n\nI reject unilateral contract revisions without reciprocal safeguards.\n\n"
        "Sabahları erken kalkarım ve günün ilk saatlerinde kimseyle konuşmadan çalışırım.\n",
        encoding="utf-8",
    )
    translation._translate_cached.cache_clear()
    translation._alternatives_cached.cache_clear()
    monkeypatch.setattr(translation, "settings", SimpleNamespace(active_provider="fake"))
    answer = ["Rejects unilateral contract revisions."]
    monkeypatch.setattr(translation, "call_llm", lambda *a, **k: answer[0])
    res = ExplainabilityEngine("BothLangs", dirs).explain_claim("Tek taraflı sözleşme değişikliğini reddeder")
    assert res["evidence_alignment_status"] == "SUPPORTED"
    answer[0] = "Accepts unilateral contract revisions."
    res = ExplainabilityEngine("BothLangs", dirs).explain_claim("Tek taraflı sözleşme değişikliğini kabul eder")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"


def test_support_in_one_language_and_conflict_in_the_other_is_contested():
    def result(status):
        return {"status": status, "aligned_quotes_count": 1, "contradicting_quotes_count": 0, "relevant_quote_indices": [0]}

    combine = ExplainabilityEngine._combine_wordings
    assert combine(result("SUPPORTED"), result("CONTRADICTED_BY_CORPUS"))["status"] == "CONTESTED"
    assert combine(result("UNSUPPORTED"), result("SUPPORTED"))["status"] == "SUPPORTED"
    assert combine(result("TOPICAL_OVERLAP_ONLY"), result("UNSUPPORTED"))["status"] == "TOPICAL_OVERLAP_ONLY"


# ---------------------------------------------------------------- ask: the label fits the answer


@pytest.mark.parametrize(
    ("verdict", "status", "limit"),
    [
        ("answered", "EVIDENCE_MATCHED", 1.0),
        ("not_answered", "NO_DIRECT_ANSWER", 0.15),
        ("unrelated", "ANSWER_NOT_SUPPORTED", 0.10),
        ("nonsense", "EVIDENCE_MATCHED", 1.0),
    ],
)
def test_ask_label_follows_the_answer(judge, monkeypatch, verdict, status, limit):
    dirs = settings.get_target_dirs("LabelUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{MUSIC}\n", encoding="utf-8")
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "The data suggests that shares are not for sale [P1].")
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    judge[1].append({"verdict": verdict})
    res = Oracle("LabelUser", dirs).ask("Would they sell music on deck to tourists?")
    assert res["evidence_status"] == status
    assert res["confidence_score"] <= limit
    assert res["answer_check"] == (verdict if verdict != "nonsense" else "not_checked")


def test_absence_followed_by_a_description_of_the_text_is_no_answer():
    assert is_abstaining_answer(
        "[P1] numaralı pasajda verilen bilgilere göre, güvertede müzik çalınacağına dair doğrudan bir ifade yer "
        "almamaktadır; metin yalnızca arıza yönetimi üzerine bir yaklaşımı aktarmaktadır [P1]."
    )
    assert is_abstaining_answer("The passages do not mention music; the text only describes repairs [P1].")
    assert not is_abstaining_answer("The passages do not mention music; she forbids every sound on deck [P1].")
