"""1.9.0: a book is searched as a whole, its broken lines are joined, and the model sees enough of it."""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine import oracle as oracle_mod
from who.engine.ensemble_simulator import EnsembleSimulator
from who.engine.oracle import ANSWER_PASSAGES, Oracle, _cited_refs
from who.engine.twin_chat import TwinChat
from who.harvest.document_ingestor import DocumentIngestor
from who.utils.line_wrap import join_wrapped_lines
from who.utils.provenance import segment_passages_with_provenance
from who.vault import passage_search as search
from who.vault.vector_embedder import VectorEmbedder

FILLER = [
    "In the spring of year {n} we mended the northern fence and counted the sheep before the rain came over the hills.",
    "My neighbour asked me about the road to the harbour in year {n}, and I told him that the bridge was still closed.",
    "The market was quiet in year {n}, so I read old newspapers and wrote letters to my cousins in the valley.",
]
FACT = "I learned to blow glass from a sailor called Tobias Wren, who had lost two fingers in a storm."


def _book(paragraphs=400, fact_at=333):
    parts = [" ".join(line.format(n=i) for line in FILLER) for i in range(paragraphs)]
    parts[fact_at] += f" {FACT}"
    return "\n\n".join(parts)


def _wrap(text, width=70):
    lines = []
    for paragraph in text.split("\n\n"):
        line = ""
        for word in paragraph.split():
            if line and len(line) + 1 + len(word) > width:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines += [line, ""]
    return "\n".join(lines)


@pytest.fixture
def book():
    dirs = settings.get_target_dirs("Glass Reader")
    (dirs.raw_data_dir / "book.md").write_text(f"---\nauthorship_mode: self\n---\n\n{_book()}\n", encoding="utf-8")
    return dirs


# ---------------------------------------------------------------- the whole text is searched


def test_the_index_may_be_partial_but_the_answer_is_found(book, monkeypatch):
    units = search.extract_target_primary_passages((book.raw_data_dir / "book.md").read_text(encoding="utf-8"), source_id="book.md")
    store = VectorEmbedder("Glass Reader", chroma_dir=book.chroma_dir)
    assert store.add_documents([{"source_id": "book.md", "passages": units}], replace=True) == 150
    assert store.passages_total > 150
    result = Oracle("Glass Reader", book).ask("Who taught him to blow glass?")
    assert FACT in result["passage_citations"][0]["quote"]

    monkeypatch.setenv("WHO_MAX_INDEXED_PASSAGES", "5000")
    assert store.add_documents([{"source_id": "book.md", "passages": units}], replace=True) == store.passages_total


def test_build_vault_says_when_the_index_is_partial(book):
    out = " ".join(CliRunner().invoke(app, ["build-vault", "--target", "Glass Reader"]).output.split())
    assert "The search by meaning uses 150 of them; the word search uses all" in out


def test_chat_and_simulate_see_the_passage_too(book):
    prompts = []
    with patch("who.engine.twin_chat.call_llm", side_effect=lambda p, **_: prompts.append(p) or "From a sailor."):
        TwinChat("Glass Reader", book).respond("Who taught you to blow glass?")
    assert FACT in prompts[0]
    pool = EnsembleSimulator("Glass Reader", book).retrieve_evidence_pool("A museum asks for a lesson in blowing glass")
    assert any(FACT in p["text"] for p in pool)


def test_a_rare_word_counts_more_than_common_ones(book):
    first = search.search_words(book.raw_data_dir, "Which storm hurt the sailor on the road to the market?", "Glass Reader", top_k=1)
    assert FACT in first[0]["text"]


def test_a_changed_file_is_read_again(book):
    assert not search.search_words(book.raw_data_dir, "accordion", "Glass Reader")
    (book.raw_data_dir / "music.md").write_text("I play the accordion at weddings.", encoding="utf-8")
    assert search.search_words(book.raw_data_dir, "accordion", "Glass Reader")[0]["metadata"]["source_id"] == "music.md"


def test_meaning_and_words_are_joined(book):
    class Store:
        index_meta = {"embedding_model": "cloud-embed"}

        def search_similar(self, query, top_k):
            return [{"text": "A quiet evening by the kiln.", "similarity_score": 0.8, "metadata": {"speaker": "TARGET_PRIMARY"}},
                    {"text": "Somebody else said this.", "similarity_score": 0.9, "metadata": {"speaker": "INTERLOCUTOR_CONTEXT"}},
                    {"text": "Hardly related.", "similarity_score": 0.1, "metadata": {"speaker": "TARGET_PRIMARY"}}]

    found = [p["text"] for p in search.search_corpus(Store(), book.raw_data_dir, "blow glass", "Glass Reader", top_k=5)]
    assert "A quiet evening by the kiln." in found[:2] and any(FACT in t for t in found[:2])
    assert "Somebody else said this." not in found and "Hardly related." not in found


# ---------------------------------------------------------------- passages


def test_passages_are_cut_between_sentences_and_never_cross_a_speaker():
    long = " ".join(f"Sentence number {i} says something about boats." for i in range(60))
    pieces = search.split_long_text(long)
    assert " ".join(pieces) == long
    assert all(len(p) <= search.PASSAGE_CHARS and p.endswith(".") for p in pieces)
    assert all(search.split_long_text("x" * 3000))
    units = [
        {"text": "I agree.", "line_start": 1, "contiguous_target_group": 1},
        {"text": "It is late.", "line_start": 2, "contiguous_target_group": 1},
        {"text": "I refuse.", "line_start": 4, "contiguous_target_group": 2},
    ]
    assert [p["text"] for p in search.build_passages(units, "a.md")] == ["I agree.\nIt is late.", "I refuse."]


def test_the_excerpt_shows_the_sentence_behind_the_answer():
    passage = _book(3, 1).split("\n\n")[1]
    excerpt = search.closest_excerpt(passage, "He learned it from the sailor Tobias Wren.")
    assert FACT in excerpt and len(excerpt) < 340
    assert search.closest_excerpt("Short.", "x") == "Short."


# ---------------------------------------------------------------- broken lines


def test_wrapped_lines_become_paragraphs():
    text = _book(12, 5)
    assert join_wrapped_lines(_wrap(text)) == text


def test_words_cut_at_the_end_of_a_line_are_whole_again():
    lines = ["Bu satır sayfanın sonuna kadar gelen uzun bir satırdır ve burada kesi\u00ad", "liyor, sonra bir sonraki satırda aynı cümle olduğu gibi devam edip gi-"] * 8
    joined = join_wrapped_lines("\n".join(lines) + "\ndiyor.")
    assert "kesiliyor" in joined and "gidiyor." in joined
    assert "\u00ad" not in joined


@pytest.mark.parametrize("text", [
    "\n".join(f"Ali: mesaj {i} geldi mi" for i in range(30)),
    "\n".join(f"- item number {i} of the shopping list for the week" for i in range(30)),
    "\n".join(f"This is a complete sentence that stands on its own line {i}." for i in range(30)),
    "\n".join("Roses are red\nviolets are blue".split("\n") * 15),
    "One line only.",
    "",
])
def test_other_texts_keep_their_lines(text):
    assert join_wrapped_lines(text) == text


def test_a_page_number_does_not_split_a_sentence():
    page = _wrap(_book(8, 3)).strip().split("\n")
    cut = next(i for i, line in enumerate(page) if i > 10 and line and page[i + 1] and not line.endswith("."))
    text = "\n".join([*page[: cut + 1], "52", "", "---", "", *page[cut + 1:]])
    assert join_wrapped_lines(text) == _book(8, 3)


def test_an_imported_book_has_whole_sentences(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text(_wrap(_book(20, 7)), encoding="utf-8")
    record = DocumentIngestor(output_dir=tmp_path / "raw", target_name="Glass Reader", authorship="self").ingest_file(source)
    assert any(FACT in p["text"] for p in record["target_passages"])


def test_a_colon_in_the_persons_own_book_is_not_a_speaker():
    text = "He explained the situation: the bridge was closed.\n\nThe order was short: nobody leaves.\n\nI stayed at home."
    speakers = {p["speaker"] for p in segment_passages_with_provenance(text, target_name="Glass Reader", authorship="self")}
    assert speakers == {"TARGET_PRIMARY"}
    # A label that comes back is a speaker, also there.
    text = "Omar: Will you sell?\n\nI said no.\n\nOmar: Think about it."
    speakers = [p["speaker"] for p in segment_passages_with_provenance(text, target_name="Glass Reader", authorship="self")]
    assert speakers == ["INTERLOCUTOR_CONTEXT", "TARGET_PRIMARY", "INTERLOCUTOR_CONTEXT"]


# ---------------------------------------------------------------- answers


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)
    monkeypatch.setattr(oracle_mod, "check_answer", lambda *_: "answered")


def test_grouped_citations_are_read():
    assert _cited_refs("Yes [P1, P4]. Also ([P7]) and [P2 and P3]. Not [Page 9].") == {"P1", "P2", "P3", "P4", "P7"}


def test_only_the_cited_passages_are_shown_as_evidence(book, provider, monkeypatch):
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *_a, **_k: "He learned it from the sailor Tobias Wren [P1].")
    question = "Which sailor from the market or the harbour taught him to blow glass?"
    result = Oracle("Glass Reader", book).ask(question)
    assert len(result["passage_citations"]) == ANSWER_PASSAGES
    assert [p["ref"] for p in result["cited_passages"]] == ["P1"]
    out = " ".join(CliRunner().invoke(app, ["ask", "--target", "Glass Reader", "--prompt", question]).output.split())
    assert "Answer backed by 1 quote" in out and "[P1]" in out and "Tobias Wren, who had lost two fingers" in out
    assert "[P2]" not in out


def test_a_second_search_uses_other_words(book, provider, monkeypatch):
    calls = []

    def model(prompt, **_):
        calls.append(prompt)
        if "single words" in prompt:
            return "glass, sailor, storm"
        if FACT in prompt:
            ref = next(line for line in prompt.splitlines() if FACT in line).split("[")[1].split(" ")[0]
            return f"A sailor taught him [{ref}]."
        return "The passages do not answer the question."

    monkeypatch.setattr(oracle_mod, "call_llm", model)
    result = Oracle("Glass Reader", book).ask("Which craft did he pick up from a mariner in a newspaper?")
    assert result["evidence_status"] == "EVIDENCE_MATCHED" and len(calls) == 3
    assert FACT in result["cited_passages"][0]["quote"]


def test_when_the_second_search_fails_too_the_first_answer_stays(book, provider, monkeypatch):
    monkeypatch.setattr(oracle_mod, "call_llm", lambda prompt, **_: "piano" if "single words" in prompt else "The passages do not answer the question.")
    result = Oracle("Glass Reader", book).ask("Does he own a piano in the valley?")
    assert result["evidence_status"] == "NO_DIRECT_ANSWER"


def test_turkish_answers_that_say_the_passages_do_not_answer_are_recognised():
    from who.utils.abstention import is_abstaining_answer

    for text in (
        "Verilen pasajlar, bahçeye ne ektiği sorusunu yanıtlamıyor.",
        "Pasajlar bu soruya cevap vermiyor.",
        "Eldeki metinler kardeşinden söz etmiyor.",
        "Bu kayıtlar evin nerede olduğunu söylemiyor.",
        "Pasajlar bu soruyu cevaplamamaktadır.",
    ):
        assert is_abstaining_answer(text), text
    for text in (
        "Komşusuyla konuşmak istediğini ama onun sorularını yanıtlamadığını anlatıyor [P1].",
        "Kitabı kardeşine verdiğini söylemiyor, sattığını söylüyor [P1].",
        "Gözlenen kanıtlara göre mektuplara cevap vermiyor [P2].",
    ):
        assert not is_abstaining_answer(text), text


def test_a_profile_built_before_learn_does_not_claim_zero_words():
    from who.vault.mindset_profiler import _NOT_COUNTED, _counted_words

    assert _counted_words({}) == 0
    assert _counted_words({"corpus_stats": {"total_words": 12}}) == 12
    assert "learn" in _NOT_COUNTED
