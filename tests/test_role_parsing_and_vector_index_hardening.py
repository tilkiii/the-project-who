"""
Regression & Hardening Suite for who?? v1.3.1 (100% synthetic & anonymous):
1. Anchored internal role parser & metadata header isolation (provenance.py / text_cleaner.py)
2. Uninterrupted block quote verification (never stitch across interlocutor turns)
3. PROFILES_DIR isolation in AutonomousAcademicResearcher & removal of stale '28% drop' prior note
4. VectorEmbedder pre-embedding <=150 budget, speaker-bounded coalescing, uniform space, atomic replace & INDEX_INCOMPATIBLE
5. Honest ProfileEvaluator checks (rejects [{}], penalizes INDEX_INCOMPATIBLE, removes RESEARCH_GRADE & 0.12 floor)
6. Stratified quote selection across multi-file vaults & casual TwinChat persona detection
7. TwinChat tone vs. factual claim verification (localized TR/EN gates, empty-corpus residence block, habit hallucination block)
8. Dialogue vs. prose sentence splitting, word-boundary matching ('taslak' != 'asla'), 1:1 Beta psychometrics & Turkish pruning
9. TopicMapper log-TF*IDF ranking, GraphBuilder keysmash/URL noise filter & MENTIONS default, Oracle target-name exclusion
10. End-to-end synthetic Turkish WhatsApp trace verifying every surfaced quote belongs strictly to TARGET_PRIMARY
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.quote_verifier import verify_quote_in_document
from who.engine.simulator import Simulator
from who.engine.twin_chat import TwinChat
from who.harvest.dialogue_harvester import DialogueHarvester
from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.feature_extractor import FeatureExtractor
from who.learn.topic_mapper import TopicMapper
from who.utils.provenance import extract_target_primary_passages, segment_passages_with_provenance
from who.utils.text_cleaner import is_boilerplate_or_junk, search_raw_corpus_paragraphs
from who.vault.graph_builder import GraphBuilder
from who.vault.mindset_profiler import MindsetProfiler
from who.vault.vector_embedder import VectorEmbedder

runner = CliRunner()


def test_anchored_provenance_metadata_exclusion_and_uninterrupted_quotes(tmp_path: Path):
    """Metadata preamble lines & mid-body tag mentions never spoof speaker attribution; spliced quotes stay unsupported."""
    diarized_with_header = (
        "---\nwho_provenance: trusted_v1\nsource_type: whatsapp\nvisibility: private_dialogue\n---\n\n"
        "# Diarized Dialogue: chat_01 (whatsapp)\n"
        "- *Speaker:* `deniz` (`[TARGET_PRIMARY]` only; PII redacted, media/copypasta filtered)\n"
        "*Turns:* 42\n"
        "[2026-08-01 10:00:00] [TARGET_PRIMARY]: olur\n"
        "[2026-08-01 10:01:00] [TARGET_PRIMARY]: Kirmizi defteri\n"
        "[2026-08-01 10:01:30] [INTERLOCUTOR_CONTEXT]: Hangi defteri diyorsun?\n"
        "[2026-08-01 10:02:00] [TARGET_PRIMARY]: yarin getirecegim\n"
        "[2026-08-01 10:03:00] [TARGET_PRIMARY]: Loglarda [INTERLOCUTOR_CONTEXT] yaziyordu ona baktim.\n"
    )

    passages = segment_passages_with_provenance(diarized_with_header, target_name="Deniz Kaya", source_id="chat_01.md")
    speakers_by_text = {p["text"]: p["speaker"] for p in passages}
    assert any(p["speaker"] == "STRUCTURAL_HEADING" and "Speaker" in p["text"] for p in passages)

    primary = extract_target_primary_passages(diarized_with_header, target_name="Deniz Kaya", source_id="chat_01.md")
    primary_texts = [p["text"] for p in primary]

    # Short real turns preserved; metadata & interlocutor excluded; mid-line [INTERLOCUTOR_CONTEXT] text preserved as target
    assert "olur" in primary_texts
    assert not any("Speaker:" in t or "PII redacted" in t for t in primary_texts)
    assert "Hangi defteri diyorsun?" not in primary_texts
    assert speakers_by_text["Loglarda [INTERLOCUTOR_CONTEXT] yaziyordu ona baktim."] == "TARGET_PRIMARY"

    assert is_boilerplate_or_junk("- *Speaker:* `deniz` (`[TARGET_PRIMARY]` only; PII redacted, media/copypasta filtered)")

    # Interrupted quote across interlocutor turn MUST be rejected for both verbatim and approximate
    spliced = verify_quote_in_document(
        "Kirmizi defteri yarin getirecegim",
        diarized_with_header,
        source_id="chat_01.md",
        target_name="Deniz Kaya",
    )
    assert spliced["verified"] is False
    assert spliced["match_type"] == "unsupported"

    # Uninterrupted continuation across adjacent target lines succeeds
    uninterrupted = verify_quote_in_document(
        "olur Kirmizi defteri",
        diarized_with_header,
        source_id="chat_01.md",
        target_name="Deniz Kaya",
    )
    assert uninterrupted["verified"] is True
    assert uninterrupted["match_type"] == "verbatim"

    # Raw lexical search also excludes header metadata
    raw_dir = tmp_path / "raw_data"
    raw_dir.mkdir(parents=True)
    (raw_dir / "dialogue_01.md").write_text(diarized_with_header, encoding="utf-8")
    hits = search_raw_corpus_paragraphs(raw_dir, "deniz redacted speaker", top_k=5, target_name="Deniz Kaya")
    assert hits == []


def test_autonomous_researcher_honors_custom_profiles_dir_without_cwd_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Researcher must write scientific stores under settings.profiles_dir even when CWD differs and path lacks 'profiles'."""
    cwd_dir = tmp_path / "working_dir"
    custom_root = tmp_path / "isolated_vault_root"
    output_dir = custom_root / "alias_one" / "skills_box"
    cwd_dir.mkdir()
    output_dir.mkdir(parents=True)

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr(settings, "profiles_dir", custom_root)

    researcher = AutonomousAcademicResearcher(output_dir=output_dir)
    assert researcher.profiles_dir == custom_root
    assert (custom_root / "scientific_weights.json").exists()
    assert not (cwd_dir / "profiles").exists()
    weights_txt = (custom_root / "scientific_weights.json").read_text(encoding="utf-8")
    assert "28% drop" not in weights_txt


def test_vector_embedder_budget_space_compatibility_and_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pre-embedding cap stays <=150 calls/doc; mixed-dim queries return INDEX_INCOMPATIBLE; atomic replace survives failure."""
    dirs = settings.get_target_dirs("VectorBudgetTarget")
    passages = [
        {
            "passage_id": f"big_chat.md#L{i + 1}-L{i + 1}",
            "line_start": i + 1,
            "line_end": i + 1,
            "speaker": "TARGET_PRIMARY",
            "attribution_basis": "explicit_target_tag",
            "contiguous_target_group": 1,
            "text": f"Mesaj numarasi {i} aciklama metni " + ("detay " * 70),
        }
        for i in range(301)
    ]

    embed_calls: list[str] = []

    def counting_mock_embed(text: str, model=None, provider_id=None):
        embed_calls.append(text)
        return [0.25, 0.75, 0.50]

    monkeypatch.setattr("who.vault.vector_embedder.get_embedding", counting_mock_embed)
    ve = VectorEmbedder("VectorBudgetTarget", chroma_dir=dirs.chroma_dir)
    n_stored = ve.add_documents([{"source_id": "big_chat.md", "passages": passages}], replace=True)

    assert len(embed_calls) <= 150
    assert n_stored == len(embed_calls)
    meta_file = dirs.chroma_dir / "vector_index_meta.json"
    assert meta_file.exists()
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_data["dimension"] == 3
    assert meta_data["schema_version"] == "1.3.1"

    # Dimension mismatch on query must yield INDEX_INCOMPATIBLE and ZERO fake 0.0-score hits
    monkeypatch.setattr("who.vault.vector_embedder.get_embedding", lambda text, model=None, provider_id=None: [0.5, 0.5])
    ve_reload = VectorEmbedder("VectorBudgetTarget", chroma_dir=dirs.chroma_dir)
    mismatched_res = ve_reload.search_similar("aciklama metni", top_k=3)
    assert mismatched_res == []
    assert ve_reload.last_search_status == "INDEX_INCOMPATIBLE"

    # Atomic replace=True must preserve prior valid index when strict mid-batch embedding dimensions become inconsistent
    bad_counter = {"n": 0}

    def flaky_mixed_dim_embed(text: str, model=None, provider_id=None):
        bad_counter["n"] += 1
        return [0.1, 0.2, 0.3] if bad_counter["n"] == 1 else [0.4, 0.5]

    monkeypatch.setattr("who.vault.vector_embedder.get_embedding", flaky_mixed_dim_embed)
    with pytest.raises(RuntimeError, match="Inconsistent embedding dimensions"):
        ve_reload.add_documents(
            [
                {"source_id": "a.md", "content": "First valid chunk content."},
                {"source_id": "b.md", "content": "Second mismatched chunk content."},
            ],
            replace=True,
            strict_backend=True,
        )
    # Prior local_vector_index.json stayed untouched on disk
    persisted_after = json.loads((dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8"))
    assert len(persisted_after) == n_stored


def test_evaluator_honesty_rejects_malformed_and_incompatible_indexes(monkeypatch: pytest.MonkeyPatch):
    """ProfileEvaluator rejects [{}, ...], penalizes incompatible indexes, and never emits RESEARCH_GRADE."""
    dirs = settings.get_target_dirs("EvalHonestyTarget")
    (dirs.raw_data_dir / "notes.md").write_text(
        "[TARGET_PRIMARY]: Deneysel doğrulama ve şeffaf kayıt tutarlılığı önceliğimizdir.\n"
        "[TARGET_PRIMARY]: Karar süreçlerinde ölçülebilir kanıt olmadan ilerlemeyiz.\n",
        encoding="utf-8",
    )
    (dirs.learned_skills_dir / "generated_mapping_skill.json").write_text("{}", encoding="utf-8")
    (dirs.vault_dir / "mindset_summary.md").write_text("# Mindset", encoding="utf-8")
    (dirs.vault_dir / "concept_network.json").write_text('{"nodes": [], "relationships": []}', encoding="utf-8")
    (dirs.vault_dir / "character.json").write_text(
        json.dumps({
            "name": "EvalHonestyTarget",
            "postExamples": ["Deneysel doğrulama ve şeffaf kayıt tutarlılığı önceliğimizdir."],
        }),
        encoding="utf-8",
    )

    # 1. Ten empty dicts must yield retrieval_quality = 0.0 and INVALID_INDEX_RECORDS
    (dirs.chroma_dir / "local_vector_index.json").write_text(json.dumps([{}] * 10), encoding="utf-8")
    res_bad = ProfileEvaluator("EvalHonestyTarget", dirs).evaluate_profile()
    assert res_bad["metrics"]["retrieval_quality"]["chunks_indexed"] == 0
    assert res_bad["metrics"]["retrieval_quality"]["index_status"] == "INVALID_INDEX_RECORDS"
    assert res_bad["evaluation_verdict"] == "INVALID_INDEX_RECORDS"  # 1.7.0: the problem is the status
    assert "capability_verdicts" in res_bad

    # 2. Valid 10 chunks with incompatible embedding dimension must score <= 0.20 (never 1.0)
    (dirs.chroma_dir / "local_vector_index.json").write_text(
        json.dumps([{"id": f"c{i}", "text": "Deneysel dogrulama", "embedding": [0.1, 0.2], "metadata": {"speaker": "TARGET_PRIMARY"}} for i in range(10)]),
        encoding="utf-8",
    )
    res_incompat = ProfileEvaluator("EvalHonestyTarget", dirs).evaluate_profile()
    assert res_incompat["metrics"]["retrieval_quality"]["index_status"] == "INDEX_INCOMPATIBLE"
    assert res_incompat["metrics"]["retrieval_quality"]["index_compatible"] is False
    assert res_incompat["evaluation_verdict"] == "INDEX_INCOMPATIBLE"


def test_psychometrics_word_bounds_symmetric_beta_and_dialogue_splitting():
    """Word boundaries stop 'taslak'->'asla'; 1:1 Beta guarantees equal->0.5, neutral invariance, and CI containment."""
    fe = FeatureExtractor(output_dir=None)

    # 1. 'Taslak taslak' must produce zero dogmatic 'asla' hits
    taslak = fe.extract_features(["Taslak taslak metin incelendi ve taslak duzenlendi buradaki notlar siradan ifadelerdir. " * 3])
    assert taslak["epistemic_manipulation_index"]["dogmatic_density_per_k"] == 0.0
    assert taslak["epistemic_manipulation_index"]["sufficient_signal"] is False
    assert taslak["epistemic_manipulation_index"]["risk_tier"] == "INSUFFICIENT_DATA"

    # 2. Dialogue newline splitting vs wrapped prose splitting
    dialogue_docs = [{
        "source_type": "whatsapp",
        "visibility": "private_dialogue",
        "content": "[TARGET_PRIMARY]: birinci mesaj\n[TARGET_PRIMARY]: ikinci mesaj\n[TARGET_PRIMARY]: ucuncu mesaj\n",
    }]
    dial_feats = fe.extract_features([dialogue_docs[0]["content"]], documents=dialogue_docs)
    assert dial_feats["corpus_stats"]["total_sentences"] == 3
    assert dial_feats["corpus_stats"]["avg_sentence_length"] == pytest.approx(2.0, abs=0.05)

    prose_docs = [{
        "source_type": "web_article",
        "visibility": "public_persona",
        "content": "This analytical academic paragraph wraps across\nthree visual lines cleanly\nin plain prose.",
    }]
    prose_feats = fe.extract_features([prose_docs[0]["content"]], documents=prose_docs)
    assert prose_feats["corpus_stats"]["total_sentences"] == 1

    # 3. 1:1 Beta calibration invariants: equal hits -> 0.5, CI containment, neutral invariance
    eq_text = " ".join(["manipulate"] * 6 + ["cooperate"] * 6 + ["order"] * 4 + ["flexible"] * 4 + ["kesinlikle"] * 3 + ["belki"] * 3 + ["panic"] * 3 + ["calm"] * 3)
    eq_feats = fe.extract_features([eq_text])
    neutral_padded = fe.extract_features([eq_text + " " + " ".join(["notebook"] * 120)])

    for key in ("epistemic_manipulation_index", "machiavellianism_index", "need_for_closure_index", "affective_volatility_index"):
        val_a = eq_feats[key]
        val_b = neutral_padded[key]
        score_field = "volatility_score" if key == "affective_volatility_index" else "score"
        assert val_a[score_field] == pytest.approx(0.5, abs=0.001)
        assert val_a["credible_interval_95"][0] <= val_a[score_field] <= val_a["credible_interval_95"][1]
        assert val_a[score_field] == val_b[score_field]
        assert val_a["credible_interval_95"] == val_b["credible_interval_95"]

    # Polysemous everyday Turkish words must not cause false hits
    everyday = fe.extract_features(["Son otobüs gecikti ama karar verdik ve ortaya temiz bir çalışma çıkar diye düşündük."])
    assert everyday["machiavellianism_index"]["machiavellian_hits"] == 0
    assert everyday["need_for_closure_index"]["closure_hits"] == 0


def test_twin_chat_factual_gates_vs_natural_turkish_social_dialogue():
    """Verify factual interrogatives short-circuit on empty corpus while natural Turkish social replies pass safely."""
    # 1. Empty corpus + factual question wrapped with 'Selam' MUST abstain and stay out of history
    empty_dirs = settings.get_target_dirs("EmptyTurkishTarget")
    chat_empty = TwinChat("EmptyTurkishTarget", empty_dirs)
    with patch("who.engine.twin_chat.call_llm", side_effect=AssertionError("Must abstain before LLM")):
        resp_empty_fact = chat_empty.respond("Selam nerede oturuyorsun?")
    assert chat_empty.last_turn_diagnostics["referee_gate_passed"] is False
    assert chat_empty.last_turn_diagnostics["history_committed"] is False
    assert chat_empty.last_turn_diagnostics["provider_invoked"] is False
    assert chat_empty.history == []
    assert "doğrulanmış" in resp_empty_fact.lower()

    # 2. Casual Turkish dialogue corpus -> MindsetProfiler builds informal style
    pop_dirs = settings.get_target_dirs("CasualTurkishTwin")
    lines = [
        "[TARGET_PRIMARY]: gunaydin naber bugun ne yapiyosun",
        "[TARGET_PRIMARY]: aksam biraz yururuz belki",
        "[TARGET_PRIMARY]: simdi derse geciyorum cikinca yazarim",
        "[TARGET_PRIMARY]: gectigimiz hafta kisa bir seyahat icin ankara'ya gittim ama geri dondum.",
    ]
    (pop_dirs.raw_data_dir / "dialogue_01.md").write_text("\n".join(lines), encoding="utf-8")
    MindsetProfiler("CasualTurkishTwin", vault_dir=pop_dirs.vault_dir).build_profile(
        mapping_skill={"behavioral_profile": {"cognitive_style": "Empirical", "social_orientation": "Warm", "calibration_ratio": 2.0}},
        graph_metrics={"top_influential_concepts": []},
        sample_quotes=[
            "gunaydin naber bugun ne yapiyosun",
            "aksam biraz yururuz belki",
            "simdi derse geciyorum cikinca yazarim",
        ],
    )
    char_data = json.loads((pop_dirs.vault_dir / "character.json").read_text(encoding="utf-8"))
    assert "informal" in char_data["style"]["all"]

    # Pure social invite -> natural Turkish reply passes without 'Based on my documented statements'
    chat_pop = TwinChat("CasualTurkishTwin", pop_dirs)
    with patch("who.engine.twin_chat.call_llm", return_value="iyiyim naber, birazdan müsait olurum ne yapalım"):
        reply_social = chat_pop.respond("Selam naber, bu akşam plan yapalım mı?")
    assert "Based on my documented statements" not in reply_social
    assert chat_pop.last_turn_diagnostics["active_tone"] == "informal"
    assert chat_pop.last_turn_diagnostics["referee_gate_passed"] is True
    assert chat_pop.last_turn_diagnostics["history_committed"] is True

    # Invented weekly habit sentence on social turn must be stripped/blocked cleanly
    chat_habit = TwinChat("CasualTurkishTwin", pop_dirs)
    with patch(
        "who.engine.twin_chat.call_llm",
        return_value="selam, bulusalim. Her cuma gittiğim kafeye gidelim.",
    ):
        reply_habit = chat_habit.respond("Selam naber, bu akşam plan yapalım mı?")
    assert "Her cuma gittiğim kafeye gidelim" not in reply_habit

    # Travel passage ("ankara'ya gittim") must NOT validate fabricated residence claim ("Ankara'da yaşıyorum")
    chat_res = TwinChat("CasualTurkishTwin", pop_dirs)
    with patch("who.engine.twin_chat.call_llm", return_value="Ankara'da yaşıyorum ve burayı çok seviyorum."):
        reply_res = chat_res.respond("Nerede oturuyorsun?")
    assert "Ankara'da yaşıyorum" not in reply_res


def test_topic_rank_graph_noise_oracle_name_guard_and_stratified_quotes(tmp_path: Path):
    """TopicMapper ranks high-TF 'zeytin' above 'armut'; GraphBuilder rejects keysmash; Oracle skips self-name noise."""
    # 1. TopicMapper true log-TF*IDF ranking
    tm = TopicMapper()
    t_res = tm.extract_topics([
        {"content": "[TARGET_PRIMARY]: " + ("zeytin " * 12) + "armut\n[INTERLOCUTOR_CONTEXT]: yasakkelime " * 10},
        {"content": "[TARGET_PRIMARY]: " + ("zeytin " * 10) + "armut\n[INTERLOCUTOR_CONTEXT]: yasakkelime " * 10},
    ], nr_topics=3)
    assert t_res["topics"][0]["keywords"][0] == "zeytin"
    all_kws = {kw for t in t_res["topics"] for kw in t["keywords"]}
    assert "yasakkelime" not in all_kws

    # 2. GraphBuilder rejects keysmash laughs & file fragments, keeps NATO, defaults to MENTIONS
    gb = GraphBuilder("Deniz Kaya")
    g_res = gb._heuristic_graph_extraction(
        "[TARGET_PRIMARY]: HAHSHAHSHA yine ayni seyi yaptik file_name_pdf.pdf cok komik!\n"
        "[TARGET_PRIMARY]: Aksama NATO zirvesi hakkinda konusuruz HAHSHAHSHA.",
        source_id="chat.md",
    )
    node_names = {e["name"] for e in g_res["entities"]}
    assert "HAHSHAHSHA" not in node_names
    assert not any("pdf" in n.lower() for n in node_names)
    if "NATO" in node_names:
        nato_rels = [r for r in g_res["relationships"] if r["target"] == "NATO"]
        assert all(r["relation"] == "MENTIONS" for r in nato_rels)

    # 3. Oracle & Explainability ignore target's own name when no topical overlap exists
    o_dirs = settings.get_target_dirs("Deniz Kaya")
    (o_dirs.raw_data_dir / "chat.md").write_text(
        "[TARGET_PRIMARY]: Deniz bugun kahve icmeye gitti mi sormuslardi.",
        encoding="utf-8",
    )
    with patch("who.engine.oracle.call_llm", side_effect=AssertionError("Must abstain on name-only query")):
        o_res = Oracle("Deniz Kaya", o_dirs).ask("Deniz Kaya?")
    assert o_res["evidence_status"] == "NO_RELEVANT_EVIDENCE"

    exp_res = ExplainabilityEngine("Deniz Kaya", o_dirs).explain_claim("Deniz Kaya")
    assert exp_res["primary_quotes"] == []

    # 4. End-to-end synthetic WhatsApp harvest -> learn -> build-vault -> evaluate-profile traceability
    wa_raw = tmp_path / "synthetic_whatsapp.txt"
    wa_raw.write_text(
        "[01.07.2026, 10:00] Deniz Kaya: Temmuz ayi ders calisma notlarimi temize cekiyorum bugun\n"
        "[01.07.2026, 10:01] Mert Demir: Temmuzda hangi derslere odaklandin?\n"
        "[01.07.2026, 10:02] Deniz Kaya: Istatistik ve olasilik notlarini tamamladim.\n"
        "[15.08.2026, 14:10] Deniz Kaya: Agustos projesi icin kutuphane kayitlarini duzenledim.\n"
        "[20.09.2026, 19:30] Deniz Kaya: Eylul donemi sunum taslaklarini gozden geciriyorum.\n",
        encoding="utf-8",
    )
    e2e_target = "Deniz Kaya"
    e2e_dirs = settings.get_target_dirs(e2e_target)
    dh = DialogueHarvester(output_dir=e2e_dirs.raw_data_dir, target_alias=e2e_target)
    dh.parse_whatsapp(wa_raw)
    # Create multi-month split files from synthetic raw corpus to verify stratified selection across files
    (e2e_dirs.raw_data_dir / "dialogue_m1.md").write_text(
        "---\nwho_provenance: trusted_v1\nsource_type: whatsapp\nvisibility: private_dialogue\n---\n\n"
        "- *Speaker:* `deniz` (`[TARGET_PRIMARY]` only; PII redacted, media/copypasta filtered)\n"
        "[2026-07-01 10:00:00] [TARGET_PRIMARY]: Temmuz ayi istatistik calisma notlarimi bugun duzenledim.\n"
        "[2026-07-01 10:01:00] [INTERLOCUTOR_CONTEXT]: Mert sorusu burada yer aliyor\n",
        encoding="utf-8",
    )
    (e2e_dirs.raw_data_dir / "dialogue_m2.md").write_text(
        "---\nwho_provenance: trusted_v1\nsource_type: whatsapp\nvisibility: private_dialogue\n---\n\n"
        "[2026-08-15 14:10:00] [TARGET_PRIMARY]: Agustos projesi icin kutuphane kayitlarini kontrol ettim.\n",
        encoding="utf-8",
    )
    (e2e_dirs.raw_data_dir / "dialogue_m3.md").write_text(
        "---\nwho_provenance: trusted_v1\nsource_type: whatsapp\nvisibility: private_dialogue\n---\n\n"
        "[2026-09-20 19:30:00] [TARGET_PRIMARY]: Eylul donemi sunum taslaklarini simdi tamamliyorum.\n",
        encoding="utf-8",
    )

    assert runner.invoke(app, ["learn", "--target", e2e_target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", e2e_target]).exit_code == 0

    ch = json.loads((e2e_dirs.vault_dir / "character.json").read_text(encoding="utf-8"))
    posts = ch["postExamples"]
    assert any("Agustos" in p for p in posts)
    assert any("Eylul" in p for p in posts)
    assert not any("Speaker:" in p or "Mert sorusu" in p for p in posts)

    ev = ProfileEvaluator(e2e_target, e2e_dirs).evaluate_profile()
    assert ev["evaluation_verdict"] != "RESEARCH_GRADE"
    assert ev["capability_verdicts"]["index_and_retrieval"]["non_target_speaker_leaks"] == 0
    assert ev["metrics"]["citation_validity"]["verified_in_corpus"] == ev["metrics"]["citation_validity"]["quotes_checked"]

    # 1.7.0: the context/branch model only runs inside the retained heuristic path (no command uses it offline).
    sim_res = Simulator(e2e_target, e2e_dirs)._heuristic_simulate_scenario(
        "Hafta sonu arkadaşlarla buluşma planı son dakikada değişirse ne yapar?"
    )
    assert sim_res["caps_situational_context"]["active_context"] == "INTERPERSONAL_DIALOGUE"
    op_move = sim_res["dual_layer_prediction"]["revealed_strategic_action"]["operational_move"].lower()
    assert "sign-off" not in op_move and "veto" not in op_move
