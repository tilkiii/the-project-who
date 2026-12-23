"""1.7.0: every number and label who?? shows is measured and can be explained in one sentence.

The people here are invented: a beekeeper with 25 words, a lighthouse keeper who hedges, and a baker whose
texts neither hedge nor assert.
"""

import json
import re

import pytest
from typer.testing import CliRunner

from who.agent.sdk import CognitiveTwin
from who.cli import app
from who.config import ProviderCallError, call_llm, settings
from who.engine.arena import SwarmArena
from who.engine.composer import Composer
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.simulator import Simulator
from who.mcp_server import TOOLS_SCHEMA, MCPServer
from who.providers.manager import provider_manager
from who.providers.offline_provider import OfflineProvider
from who.vault.vector_embedder import HASH_MODEL

runner = CliRunner()

BEEKEEPER = "Ruth Example"
BEES = (
    "I keep three beehives behind the house. In spring I check them every morning. "
    "On Saturdays I fix bicycles for the children on our street.\n"
)

KEEPER = "Ilse Beispiel"
LIGHTHOUSE = (
    "The lamp perhaps needs a new wick before winter, and the stairs might need paint as well. "
    "I think the fog seems thicker this year, but maybe that is only my eyes getting older. "
    "Ships could pass closer to the rocks when the wind turns, so I keep the log carefully. "
    "The keeper before me always wrote the weather at six in the morning, and I never skip it either. "
    "On calm nights I read old letters from my sister, who lives by the canal in the city. "
    "She writes about the market, the bridges and the price of bread, and I write back about gulls. "
    "It is possible that the station closes in a few years; the letters from the office suggest it. "
    "Perhaps I will move inland then, or perhaps I will stay in the village and mend nets for the fishermen.\n"
)

BAKER = "Bram Voorbeeld"
BAKERY = (
    "The oven is lit at four in the morning. I weigh the flour, the water and the salt for the first dough. "
    "The rye loaves go in first because they need the most heat. Then come the white rolls and the buns. "
    "At seven my neighbour opens the shutters and the first customers come in from the tram stop. "
    "On Tuesdays the miller brings ten sacks of flour on his cart and we drink coffee in the back room. "
    "In summer I bake fewer loaves and more fruit tarts with cherries from the market. "
    "The shop closes at two in the afternoon, and then I clean the trays and sweep the floor. "
    "In the evening I write the orders for the next day in a blue notebook on the counter.\n"
)

# Words that describe the method rather than the person, or that suggest a precision who?? does not have.
BANNED = re.compile(
    r"\b(ising|hamiltonian|ferromagnetic|antiferromagnetic|schottky|helmholtz|softmax|nash|subgame|"
    r"jensen-shannon|brier|calibrated|epistemic|scientific integrity|gds|caps)\b",
    re.IGNORECASE,
)
# A percent sign is allowed only where its meaning is stated in the same line. None is needed today.
PERCENT_ALLOWED: list = []


def _plain_word_problems(text: str, where: str) -> list:
    problems = [f"{where}: '{m.group(0)}'" for m in BANNED.finditer(text)]
    for line in text.splitlines():
        if "%" in line and not any(allowed in line for allowed in PERCENT_ALLOWED):
            problems.append(f"{where}: percent in '{line.strip()[:120]}'")
    return problems


def _strings(value):
    """Every text value in a result (keys are internal and may keep their old names)."""
    if isinstance(value, dict):
        return [t for v in value.values() for t in _strings(v)]
    if isinstance(value, list):
        return [t for v in value for t in _strings(v)]
    return [value] if isinstance(value, str) else []


def _run(*args):
    result = runner.invoke(app, list(args))
    # On GitHub Actions the help is printed in colour; the colour codes are not part of the text.
    return result.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def _build(tmp_path, name, text):
    docs = tmp_path / f"docs_{name.split()[0].lower()}"
    docs.mkdir()
    (docs / "notes.md").write_text(text, encoding="utf-8")
    for step in (
        ["harvest", "--target", name, "--docs-dir", str(docs), "--authorship", "self"],
        ["learn", "--target", name],
        ["build-vault", "--target", name],
    ):
        code, out = _run(*step)
        assert code == 0, out
    return settings.get_target_dirs(name, create=False)


class _FailingProvider(OfflineProvider):
    """A configured provider whose calls fail. It embeds like the offline one, so the built index still fits."""

    provider_id = "failing"
    display_name = "Failing Provider"

    def generate(self, *args, **kwargs):
        raise RuntimeError("quota exceeded")


def _use_provider(monkeypatch, fake):
    """Swap the provider after the profile is built, so building is unaffected."""
    offline = provider_manager.get_provider("offline")
    monkeypatch.setenv(f"{fake.provider_id.upper()}_EMBEDDING_MODEL", HASH_MODEL)
    monkeypatch.setattr(provider_manager, "detect_active_provider", lambda: fake)
    monkeypatch.setattr(provider_manager, "get_provider", lambda provider_id=None: offline if provider_id == "offline" else fake)
    return fake


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    from who.utils.logger import console

    monkeypatch.setattr(console, "width", 200)


# A. evaluate-profile counts, it does not score.
def test_evaluate_profile_has_no_score_and_says_what_it_checks(tmp_path):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    result = ProfileEvaluator(BEEKEEPER, dirs).evaluate_profile()

    for removed in ("overall_evaluation_score", "overall_score_pct"):
        assert removed not in result
    assert "profile_consistency" not in result["metrics"]
    assert "hallucination_rate" not in result["metrics"]
    assert result["own_text"]["words"] == 25
    assert result["evaluation_verdict"] == "TOO_LITTLE_TEXT"

    code, out = _run("evaluate-profile", "--target", BEEKEEPER)
    assert code == 0, out
    assert "25 words" in out
    assert "too little text" in out
    assert "It does not measure how accurately the twin answers." in " ".join(out.split())
    assert "%" not in out


# B. explain gives real passage counts and no percentage.
def test_explain_reports_passage_counts_not_percentages(tmp_path):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    res = ExplainabilityEngine(BEEKEEPER, dirs).explain_claim("I fix bicycles for the children")

    assert res["evidence"] == {"supporting": 1, "contradicting": 0, "sources": 1, "checked_by": "words"}
    assert "%" not in res["required_phrasing"]
    assert "confidence_score" not in res and "confidence_rating_str" not in res  # removed in 2.0

    unrelated = ExplainabilityEngine(BEEKEEPER, dirs).explain_claim("She plays the trumpet in an orchestra")
    assert unrelated["evidence"]["supporting"] == 0
    assert unrelated["evidence"]["contradicting"] == 0

    code, out = _run("explain", "--target", BEEKEEPER, "--claim", "I fix bicycles for the children")
    assert code == 0, out
    assert "1 passage for, 0 against, from 1 source" in out
    assert "words only (no AI provider)" in out
    assert "%" not in out


def test_offline_ask_shows_passages_and_no_canned_answer(tmp_path):
    _build(tmp_path, BEEKEEPER, BEES)
    code, out = _run("ask", "--target", BEEKEEPER, "--prompt", "What do you do on Saturdays?")
    assert code == 0, out
    assert "Closest passages (no AI provider)" in out
    assert "fix bicycles" in out
    assert "consistent analytical stance" not in out
    assert "%" not in out


# C. Commands whose answer must come from a model do not run without one.
@pytest.mark.parametrize(
    "args",
    [
        ["simulate", "--target", BEEKEEPER, "--scenario", "A neighbour asks to borrow your car."],
        ["simulate", "--target", BEEKEEPER, "--scenario", "A neighbour asks to borrow your car.", "--monte-carlo"],
        ["compose", "--target", BEEKEEPER, "--goal", "Invite her to a street party."],
    ],
)
def test_provider_only_commands_stop_offline(tmp_path, args):
    _build(tmp_path, BEEKEEPER, BEES)
    code, out = _run(*args)
    flat = " ".join(out.split())
    assert code == 1
    assert "needs an AI provider" in flat and "who-twin init" in flat
    assert "`explain` and `ask` work without one." in flat
    assert "%" not in out


def test_arena_stops_offline(tmp_path):
    _build(tmp_path, BEEKEEPER, BEES)
    _build(tmp_path, KEEPER, LIGHTHOUSE)
    code, out = _run("arena", "--targets", f"{BEEKEEPER},{KEEPER}", "--topic", "Should the street get a bike lane?")
    assert code == 1
    assert "needs an AI provider" in " ".join(out.split())
    assert not (settings.profiles_dir / "arena_debates").exists()


def test_sdk_and_mcp_return_requires_provider(tmp_path):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    twin = CognitiveTwin(BEEKEEPER)
    assert twin.simulate_scenario("Borrow the car?")["status"] == "REQUIRES_LLM_PROVIDER"
    assert twin.simulate_monte_carlo("Borrow the car?", iterations=3)["status"] == "REQUIRES_LLM_PROVIDER"
    assert twin.compose_outreach("Invite her")["status"] == "REQUIRES_LLM_PROVIDER"
    assert Simulator(BEEKEEPER, dirs).simulate_scenario("x")["status"] == "REQUIRES_LLM_PROVIDER"
    _build(tmp_path, KEEPER, LIGHTHOUSE)
    debate = SwarmArena([BEEKEEPER, KEEPER], topic="bikes").run_debate()
    assert debate["status"] == "REQUIRES_LLM_PROVIDER" and "transcript" not in debate

    server = MCPServer()
    res = server.execute_tool("who_simulate", {"target": BEEKEEPER, "scenario": "Borrow the car?"})
    assert res["status"] == "REQUIRES_LLM_PROVIDER" and "who-twin init" in res["message"]
    res = server.execute_tool("who_compose_outreach", {"target": BEEKEEPER, "goal": "Invite her"})
    assert res["status"] == "REQUIRES_LLM_PROVIDER"


def test_strict_call_raises_instead_of_falling_back(monkeypatch):
    _use_provider(monkeypatch, _FailingProvider())
    with pytest.raises(ProviderCallError, match="Failing Provider"):
        call_llm("hello", fallback=False)
    # The default still falls back for the older callers.
    assert isinstance(call_llm("hello"), str)


def test_a_failed_provider_gives_an_error_not_a_template(tmp_path, monkeypatch):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    _build(tmp_path, KEEPER, LIGHTHOUSE)
    _use_provider(monkeypatch, _FailingProvider())
    sim = Simulator(BEEKEEPER, dirs).simulate_scenario("Would you lend your bicycle tools?")
    assert sim["status"] == "PROVIDER_FAILED" and "quota exceeded" in sim["message"]
    assert "simulation_analysis" not in sim

    composed = Composer(BEEKEEPER, dirs).compose_outreach("Invite her to a street party.")
    assert composed["status"] == "PROVIDER_FAILED" and "optimized_final_pitch" not in composed

    debate = SwarmArena([BEEKEEPER, KEEPER], topic="bikes", output_dir=tmp_path / "arena").run_debate()
    assert debate["status"] == "PROVIDER_FAILED" and "synthesis" not in debate
    assert not (tmp_path / "arena").exists()

    code, out = _run("compose", "--target", BEEKEEPER, "--goal", "Invite her")
    assert code == 1 and "did not answer" in out


def test_simulate_with_a_provider_shows_the_answer_and_its_passages(tmp_path, monkeypatch):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    seen = {}

    class _Answering(_FailingProvider):
        provider_id = "answering"

        def generate(self, prompt, *args, **kwargs):
            seen["prompt"] = prompt
            return "She would probably lend the bicycle tools, since she fixes bikes for children [Q1]."

    _use_provider(monkeypatch, _Answering())

    res = Simulator(BEEKEEPER, dirs).simulate_scenario("Would you lend your bicycle tools to the children?")
    assert res["status"] == "OK" and res["cited_passages"] == ["Q1"]
    for removed in ("confidence_score", "calibration_metrics", "caps_situational_context", "dual_layer_prediction"):
        assert removed not in res
    assert "SOFTMAX" not in seen["prompt"] and "CAPS" not in seen["prompt"]

    code, out = _run("simulate", "--target", BEEKEEPER, "--scenario", "Would you lend your bicycle tools?")
    assert code == 0, out
    assert "How Ruth Example might react" in out and "Q1 ★" in out
    assert not _plain_word_problems(out, "simulate")


# D. Labels only with data.
def test_a_thin_profile_gets_no_style_or_trait_labels(tmp_path):
    dirs = _build(tmp_path, BEEKEEPER, BEES)
    skill = json.loads((dirs.learned_skills_dir / "generated_mapping_skill.json").read_text(encoding="utf-8"))
    behavioral = skill["behavioral_profile"]
    assert behavioral["cognitive_style"] is None
    assert behavioral["cognitive_style_note"] == "not enough text (25 words)"
    assert "social_orientation" not in behavioral
    rules = " ".join(skill["generation_rules"])
    for label in ("Decisive", "Assertive", "Individualist", "Collectivist", "Confidence Score"):
        assert label not in rules

    summary = (dirs.vault_dir / "mindset_summary.md").read_text(encoding="utf-8")
    character = (dirs.vault_dir / "character.json").read_text(encoding="utf-8")
    for text in (summary, character):
        for label in ("Decisive", "Individualist", "Probabilistic", "coherence is high", "male"):
            assert label not in text
    assert "Not shown: not enough text (25 words)." in summary
    assert "none found among" in summary
    assert "Loss" not in summary or "not enough data" in summary


def test_zero_hedging_words_is_not_decisive(tmp_path):
    dirs = _build(tmp_path, BAKER, BAKERY)
    skill = json.loads((dirs.learned_skills_dir / "generated_mapping_skill.json").read_text(encoding="utf-8"))
    behavioral = skill["behavioral_profile"]
    assert behavioral["cognitive_style"] is None
    assert behavioral["cognitive_style_note"].startswith("not enough words that hedge or assert (0 in ")


def test_a_hedging_writer_gets_a_style_from_counted_words(tmp_path):
    dirs = _build(tmp_path, KEEPER, LIGHTHOUSE)
    skill = json.loads((dirs.learned_skills_dir / "generated_mapping_skill.json").read_text(encoding="utf-8"))
    assert skill["behavioral_profile"]["cognitive_style"] == "Hedges more than asserts"
    summary = (dirs.vault_dir / "mindset_summary.md").read_text(encoding="utf-8")
    assert "Hedges more than asserts" in summary


def test_thin_and_ready_status_in_targets_and_sdk(tmp_path):
    _build(tmp_path, BEEKEEPER, BEES)
    _build(tmp_path, KEEPER, LIGHTHOUSE)
    code, out = _run("targets")
    assert code == 0, out
    assert "THIN (25 words)" in out and "READY" in out

    thin = CognitiveTwin(BEEKEEPER).get_profile()
    assert thin["status"] == "THIN" and thin["own_words"] == 25
    assert any("25 words" in w for w in thin["warnings"])
    assert CognitiveTwin(KEEPER).get_profile()["status"] == "READY"
    from who.agent.sdk import list_targets

    statuses = {t["name"]: t["status"] for t in list_targets()}
    assert statuses == {BEEKEEPER: "THIN", KEEPER: "READY"}
    mcp_profile = MCPServer().execute_tool("who_get_profile", {"target": KEEPER})
    assert mcp_profile["status"] == "READY"
    assert not _plain_word_problems("\n".join(_strings(mcp_profile)), "MCP get_profile")
    # A thin profile stays usable.
    assert CognitiveTwin(BEEKEEPER).explain("I keep three beehives")["evidence"]["supporting"] == 1


# E. Plain words in everything a user reads offline.
def test_offline_output_uses_plain_words(tmp_path):
    dirs = _build(tmp_path, KEEPER, LIGHTHOUSE)
    _build(tmp_path, BEEKEEPER, BEES)
    problems = []

    code, out = _run("--help")
    problems += _plain_word_problems(out, "--help")
    commands = re.findall(r"^│ ([a-z][a-z-]+) ", out, flags=re.MULTILINE)
    assert "simulate" in commands and "evaluate-profile" in commands
    for command in commands:
        code, out = _run(command, "--help")
        problems += _plain_word_problems(out, f"{command} --help")

    for args in (
        ["learn", "--target", KEEPER],
        ["build-vault", "--target", KEEPER],
        ["targets"],
        ["evaluate-profile", "--target", KEEPER],
        ["explain", "--target", KEEPER, "--claim", "The keeper writes the weather every morning"],
        ["ask", "--target", KEEPER, "--prompt", "What does she read on calm nights?"],
        ["psych-insights", "--target", KEEPER],
        ["topics", "--target", KEEPER],
        ["graph", "--target", KEEPER],
        ["sources", "--target", KEEPER],
        ["simulate", "--target", KEEPER, "--scenario", "The station closes."],
        ["arena", "--targets", f"{KEEPER},{BEEKEEPER}", "--topic", "Lighthouses"],
        ["doctor"],
    ):
        code, out = _run(*args)
        problems += _plain_word_problems(out, " ".join(args[:1]))

    for path in sorted([*dirs.vault_dir.glob("*.md"), dirs.vault_dir / "character.json"]):
        problems += _plain_word_problems(path.read_text(encoding="utf-8"), path.name)
    skill = json.loads((dirs.learned_skills_dir / "generated_mapping_skill.json").read_text(encoding="utf-8"))
    problems += _plain_word_problems("\n".join(skill["generation_rules"]), "generation_rules")
    prompts = json.loads((dirs.learned_skills_dir / "optimized_prompts.json").read_text(encoding="utf-8"))
    problems += _plain_word_problems("\n".join(prompts["compiled_templates"].values()), "optimized_prompts")

    server = MCPServer()
    for tool in TOOLS_SCHEMA:
        problems += _plain_word_problems(json.dumps(tool), f"MCP tool {tool['name']}")
    explained = server.execute_tool("who_explain", {"target": KEEPER, "claim": "She writes to her sister"})
    problems += _plain_word_problems(explained["required_phrasing"], "MCP explain")

    assert not problems, "\n".join(problems)


# One sentence must show the whole claim: words from two unrelated passages must not add up to "Supported".
@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("Sells cars", "PARTIALLY_SUPPORTED"),
        ("Repairs clocks", "PARTIALLY_SUPPORTED"),
        ("Sells clocks and cars", "PARTIALLY_SUPPORTED"),
        ("Repairs cars", "SUPPORTED"),
        ("Sells clocks", "SUPPORTED"),
        ("Repairs cars and sells clocks", "SUPPORTED"),
        ("Arabaları satar", "PARTIALLY_SUPPORTED"),
        ("Saatleri satar", "SUPPORTED"),
        ("Arabaları yıkar ve saatleri satar", "SUPPORTED"),
    ],
)
def test_words_from_two_passages_do_not_add_up(claim, expected):
    if claim.startswith(("Araba", "Saat")):
        passages = ["Cuma günleri arabaları yıkarım.", "Fuarda saatleri satarım."]
    else:
        passages = ["I repair cars on Fridays.", "I sell clocks at the fair."]
    engine = ExplainabilityEngine(KEEPER, settings.get_target_dirs(KEEPER))
    result = engine._assess_claims(claim, passages, {})
    assert result["status"] == expected, result
