"""1.6.7: a Turkish negative verb denies its clause once, and unlabelled interview text is not simply the subject's."""

import pytest

from who.engine.claim_verifier import compare
from who.utils.provenance import segment_passages_with_provenance

FORMS = [
    # clause, positive claim verb, negative claim verb, negative first-person verbs
    ("toplantıya geç", "kalır", "kalmaz", ["kalmam", "kalmıyorum", "kalmadım", "kalmayız"]),
    ("komşudan borç", "alır", "almaz", ["almam", "almıyorum", "almadım", "almayız"]),
    ("bisikletle işe", "gider", "gitmez", ["gitmem", "gitmiyorum", "gitmedim", "gitmeyeceğim"]),
    ("müşteriye yalan", "söyler", "söylemez", ["söylemem", "söylemiyoruz", "söylemedik", "söylemeyiz"]),
]


@pytest.mark.parametrize("adverb", ["", "asla ", "hiç ", "hiçbir zaman "])
@pytest.mark.parametrize(("clause", "does", "does_not", "verbs"), FORMS)
def test_a_turkish_denial_is_never_read_the_other_way(clause, does, does_not, verbs, adverb):
    for verb in verbs:
        for sentence in (f"{adverb}{clause} {verb}.", f"{clause} {adverb}{verb}."):
            assert compare(f"{clause} {does}", sentence) == "contradicting", sentence
            for claim in (f"{clause} {does_not}", f"asla {clause} {does_not}", f"hiçbir zaman {clause} {does_not}"):
                assert compare(claim, sentence) == "aligned", (claim, sentence)


def test_a_turkish_statement_is_not_a_denial():
    assert compare("Komşudan borç almaz", "Komşudan borç alırım.") == "contradicting"
    assert compare("Komşudan borç alır", "Komşudan borç alırım.") == "aligned"
    assert compare("Sabahları namaz kılar", "Sabahları kıldığım namaz.") != "contradicting"


def test_another_clause_keeps_its_own_direction():
    sentence = "Komşudan borç almam, komşuya kitap veririm."
    assert compare("Komşuya kitap verir", sentence) != "contradicting"


def _speakers(text, authorship="interview"):
    passages = segment_passages_with_provenance(text, target_name="Lale Kurmaca", authorship=authorship)
    return {p["text"]: p["speaker"] for p in passages}


LABELLED = """The gardener arrived late and looked tired.

Interviewer: What do you think about roses?

I personally find them overrated.

Lale Kurmaca: I grow tulips only.
They need less water.

My father taught me that.

The reporter then walked through the greenhouse alone."""


@pytest.mark.parametrize("authorship", ["interview", "auto"])
def test_unlabelled_text_in_a_labelled_interview(authorship):
    who = _speakers(LABELLED, authorship)
    assert who["The gardener arrived late and looked tired."] == "ATTRIBUTION_UNKNOWN"
    assert who["I personally find them overrated."] == "INTERLOCUTOR_CONTEXT"
    assert who["The reporter then walked through the greenhouse alone."] == "ATTRIBUTION_UNKNOWN"
    assert who["I grow tulips only."] == who["They need less water."] == who["My father taught me that."] == "TARGET_PRIMARY"


def test_answers_without_a_label_are_still_answers():
    who = _speakers("Kısa bir giriş yazısı.\n\nGazeteci: Gülleri sever misiniz?\n\nHayır, lale yetiştiririm.")
    assert who == {
        "Kısa bir giriş yazısı.": "ATTRIBUTION_UNKNOWN",
        "Gülleri sever misiniz?": "INTERLOCUTOR_CONTEXT",
        "Hayır, lale yetiştiririm.": "TARGET_PRIMARY",
    }


def test_a_turkish_answer_goes_on_in_the_first_person():
    who = _speakers("Gazeteci: Neden lale?\nLale Kurmaca: Az su ister.\n\nBabamdan öğrendim.\n\nSera o gün çok sıcaktı.")
    assert who["Babamdan öğrendim."] == "TARGET_PRIMARY"
    assert who["Sera o gün çok sıcaktı."] == "ATTRIBUTION_UNKNOWN"


def test_the_persons_own_text_is_unchanged():
    assert set(_speakers(LABELLED.replace("Interviewer: ", ""), "self").values()) == {"TARGET_PRIMARY"}


BAKER = """Selin Uysal opened the bakery before sunrise.

It smelled of rye.

Interviewer: Why at night?

You could also start at noon.

Selin Uysal: Two things matter: flour and time.

I never hurry the dough.

Interviewer: Do you use ready yeast?

Selin Uysal: No.

Selin Uysal then closed the shop."""


def _baker(text, authorship="interview"):
    passages = segment_passages_with_provenance(text, target_name="Selin Uysal", authorship=authorship)
    return {p["text"]: p["speaker"] for p in passages}


def test_only_the_labelled_answers_are_the_persons():
    who = _baker(BAKER)
    own = {t for t, s in who.items() if s == "TARGET_PRIMARY"}
    assert own == {"Two things matter: flour and time.", "I never hurry the dough.", "No."}
    assert who["You could also start at noon."] == "INTERLOCUTOR_CONTEXT"
    assert who["It smelled of rye."] == "ATTRIBUTION_UNKNOWN"


def test_an_interview_without_labels_belongs_to_nobody():
    assert set(_baker("I bake at night.\n\nWhy at night?\n\nThe bread must be ready.").values()) == {"ATTRIBUTION_UNKNOWN"}


def test_a_colon_inside_an_answer_does_not_end_it():
    who = _baker("Interviewer: What matters?\n\nSelin Uysal: Listen.\n\nTwo things matter: flour and time.\n\nI learned it early.")
    assert who["I learned it early."] == "TARGET_PRIMARY"


NOUNS = (
    "artık tamam eğitim üretim yönetim yatırım indirim bildirim yardım kritik politik pratik estetik mantık istatistik "
    "otantik oturum ritim"
).split()


def _after_an_answer(paragraph):
    text = f"Gazeteci: Neden meşe?\n\nTuna Örnek: Dayanıklıdır.\n\n{paragraph}"
    passages = segment_passages_with_provenance(text, target_name="Tuna Örnek", authorship="interview")
    return passages[-1]["speaker"]


@pytest.mark.parametrize("noun", NOUNS)
def test_a_noun_that_ends_like_a_verb_is_not_the_first_person(noun):
    assert _after_an_answer(f"Atölyede {noun} üzerine çok şey yazıldı.") == "ATTRIBUTION_UNKNOWN"
    assert _after_an_answer(f"Köşedeki tabelada yazan {noun}.") == "ATTRIBUTION_UNKNOWN"


@pytest.mark.parametrize(
    "paragraph",
    [
        "Tahtayı iki yıl kuruturum.",
        "Sonra dükkânı kapattık.",
        "Acele etmem.",
        "Cilayı elle sürüyorum, makine yok.",
        "Çırakları ben seçtim.",
        "Gelecek yıl taşınacağız.",
    ],
)
def test_a_verb_at_the_end_shows_the_first_person(paragraph):
    assert _after_an_answer(paragraph) == "TARGET_PRIMARY"


@pytest.mark.parametrize("paragraph", ["The council held a referendum.", "He left in the interim.", "Usta sustu, çırak güldü."])
def test_a_reporters_line_is_not_the_first_person(paragraph):
    assert _after_an_answer(paragraph) == "ATTRIBUTION_UNKNOWN"
