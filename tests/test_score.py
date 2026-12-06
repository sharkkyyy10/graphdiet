import numpy as np

from graphdiet.extract import Triple
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Scorer, cue_relations, question_year


def small() -> KnowledgeGraph:
    t = [
        Triple("Ada Lin", "founded", "Acme Labs", 2001, "d1.s1", "d1", 2020),
        Triple("Ada Lin", "born_in", "Kelmora", None, "d1.s2", "d1", 2020),
        Triple("Omar Fil", "works_at", "Acme Labs", 2010, "d1.s3", "d1", 2020),
        Triple("Omar Fil", "born_in", "Zandford", None, "d1.s4", "d1", 2020),
        Triple("Omar Fil", "ceo_of", "Acme Labs", 2015, "d1.s5", "d1", 2020),
        Triple("Wei Ito", "ceo_of", "Acme Labs", 2021, "d1.s6", "d1", 2020),
    ]
    return KnowledgeGraph.from_triples(t)


def test_cues_and_years() -> None:
    assert cue_relations("Where was the founder of X born?") == {"founded", "born_in"}
    assert cue_relations("Who ran X in 2019?") == {"ceo_of"}
    assert question_year("Who ran X in 2019?") == 2019
    assert question_year("Who founded X?") is None


def test_pagerank_is_a_distribution_and_prizes_are_normalised() -> None:
    sc = Scorer(small())
    p = sc.score("Where was the founder of Acme Labs born?", biased=False)
    assert p.seeds == ["Acme Labs"]
    assert np.max(p.prize) == 1.0 and np.min(p.prize) >= 0
    full = sc.pagerank(["Acme Labs"])
    assert 0 < float(full.sum()) < 1  # the rest of the mass sits on entities


def test_relation_biased_walk_follows_the_question() -> None:
    kg = small()
    sc = Scorer(kg)
    idx = {f.key: f.id for f in kg.facts}
    founder_birth = idx[("Ada Lin", "born_in", "Kelmora")]
    employee_birth = idx[("Omar Fil", "born_in", "Zandford")]
    q = "Where was the founder of Acme Labs born?"
    biased = sc.score(q)
    assert biased.prize[founder_birth] > biased.prize[employee_birth]
    plain = sc.score(q, biased=False)
    assert (
        plain.prize[founder_birth] <= plain.prize[employee_birth]
        or plain.prize[founder_birth] < biased.prize[founder_birth] * 2
    )


def test_recency_prefers_the_tenure_closest_to_the_year() -> None:
    kg = small()
    sc = Scorer(kg)
    idx = {f.key: f.id for f in kg.facts}
    p = sc.score("Who ran Acme Labs in 2016?")
    assert (
        p.prize[idx[("Omar Fil", "ceo_of", "Acme Labs")]] > p.prize[idx[("Wei Ito", "ceo_of", "Acme Labs")]]
    )


def test_no_seeds_means_no_prize() -> None:
    p = Scorer(small()).score("Who founded Nowhere Corp?")
    assert p.seeds == [] and float(np.max(p.prize)) == 0.0 and p.pool(10) == []
