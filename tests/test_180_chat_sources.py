"""1.8.0: chat shows which text each close sentence comes from, and short sentences count."""

from unittest.mock import patch

from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine.twin_chat import CHAT_QUOTES, TwinChat

ORCHARD = "I prune the old pear trees every winter.\n\nThe village pays for the water of the orchard.\n\nI sold my boat.\n"


def _profile(name):
    dirs = settings.get_target_dirs(name)
    (dirs.raw_data_dir / "orchard.md").write_text(f"---\nauthorship_mode: self\n---\n\n{ORCHARD}", encoding="utf-8")
    return dirs


def _chat(name, reply, question="What do you do with the pear trees?"):
    _profile(name)
    with patch("who.engine.twin_chat.call_llm", return_value=reply):
        return CliRunner().invoke(app, ["chat", "--target", name], input=f"{question}\nexit\n").output


def test_the_source_file_is_shown_with_the_sentence():
    out = " ".join(_chat("Orchard User", "I prune the old pear trees every winter.").split())
    assert '"I prune the old pear trees every winter." (orchard.md)' in out
    assert "The village pays" not in out  # shares no words with the reply


def test_a_rejected_reply_shows_no_source():
    out = _chat("Orchard Liar", "I was born in Paris and my wife is a famous surgeon.")
    assert "orchard.md" not in out


def test_a_reply_with_brackets_is_shown_as_written():
    assert "[every winter]" in _chat("Orchard Marks", "I prune the old pear trees [every winter].")


def test_short_sentences_reach_the_model():
    chat = TwinChat("Orchard Short", _profile("Orchard Short"))
    prompts = []

    def model(prompt, **_):
        prompts.append(prompt)
        return "I sold my boat."

    with patch("who.engine.twin_chat.call_llm", side_effect=model), patch.object(
        chat.vector_store, "search_similar", return_value=[]
    ):
        chat.respond("Did you sell the boat?")
    assert '- Quotation: "I sold my boat."' in prompts[0]
    assert prompts[0].count("- Quotation:") <= CHAT_QUOTES
