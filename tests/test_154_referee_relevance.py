"""1.5.4: the scientific referee must not accept an irrelevant study as evidence for a trait."""

from who.learn.scientific_referee import ScientificReferee

APPLE = {
    "title": "Apple size and annual rainfall in orchards",
    "abstract": "Across N = 1000 orchards apple size correlated with rainfall, r = 0.32, p < 0.001.",
    "source": "arxiv",
    "sample_size": 1000,
    "r": 0.32,
    "p_value": 0.0005,
    "venue": "arxiv",
}

RELEVANT = {
    "title": "Loss aversion in everyday choices",
    "abstract": "We measured loss aversion in N = 900 adults; r = 0.05, p = 0.20.",
    "source": "pubmed",
    "sample_size": 900,
    "r": 0.05,
    "p_value": 0.20,
    "venue": "journal of behavioral decision making",
}


def test_irrelevant_study_is_rejected_for_any_trait(tmp_path):
    ref = ScientificReferee(profiles_dir=tmp_path)
    for marker, terms in (
        ("loss_aversion_beta", ["loss aversion", "prospect theory"]),
        ("need_for_closure", ["need for closure", "cognitive closure"]),
    ):
        res = ref.evaluate_and_rank_corpus([APPLE], marker=marker, relevance_terms=terms)
        assert res["approved_count"] == 0
        assert res["gold_standard_papers"] == []
        assert res["consensus_is_default_prior"] is True
        assert res["ranked_papers"][0]["rigor_tier"] == "REJECTED_IRRELEVANT"


def test_relevant_null_result_is_kept_and_not_penalised_for_disagreeing_with_prior(tmp_path):
    ref = ScientificReferee(profiles_dir=tmp_path)
    ev = ref.score_paper_rigor(RELEVANT, marker="loss_aversion_beta", relevance_terms=["loss aversion"])
    assert ev["relevance_status"] == "RELEVANT"
    assert ev["rigor_tier"] != "REJECTED_IRRELEVANT"
    near_prior = dict(RELEVANT, r=0.25, abstract="loss aversion N = 900, r = 0.25, p = 0.20")
    ev_near = ref.score_paper_rigor(near_prior, marker="loss_aversion_beta", relevance_terms=["loss aversion"])
    assert ev["scores"]["consensus_score"] == ev_near["scores"]["consensus_score"]


def test_unchecked_relevance_cannot_be_gold_standard(tmp_path):
    ref = ScientificReferee(profiles_dir=tmp_path)
    ev = ref.score_paper_rigor(dict(APPLE, venue="nature"), marker="general")
    assert ev["relevance_status"] == "UNCHECKED"
    assert ev["rigor_tier"] != "GOLD_STANDARD"
