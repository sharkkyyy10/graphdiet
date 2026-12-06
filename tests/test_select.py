import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from graphdiet.extract import KINDS, Triple
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem, Scorer
from graphdiet.select import METHODS, is_connected, knapsack, pcst, select, topk, total_cost, total_prize
from graphdiet.world import World, WorldConfig, generate

PEOPLE = [f"Ada P{i}" for i in range(6)]
COMPANIES = [f"Corp{i} Labs" for i in range(6)]
CITIES = [f"City{i}" for i in range(4)]
PRODUCTS = [f"Nova X{i}" for i in range(4)]
POOLS = {"person": PEOPLE, "company": COMPANIES, "city": CITIES, "product": PRODUCTS}


@st.composite
def graphs(draw: st.DrawFn) -> KnowledgeGraph:
    n = draw(st.integers(1, 40))
    triples = []
    for k in range(n):
        rel = draw(st.sampled_from(sorted(KINDS)))
        sk, ok = KINDS[rel]
        s = draw(st.sampled_from(POOLS[sk]))
        o = draw(st.sampled_from([x for x in POOLS[ok] if x != s]))
        date = draw(st.one_of(st.none(), st.integers(1950, 2025)))
        triples.append(Triple(s, rel, o, date, f"d{k + 1}.s1", f"d{k + 1}", 2020))
    return KnowledgeGraph.from_triples(triples)


@st.composite
def problems(draw: st.DrawFn) -> tuple[KnowledgeGraph, Problem, int]:
    kg = draw(graphs())
    seeds = draw(st.lists(st.sampled_from(kg.entities), min_size=1, max_size=2, unique=True))
    scorer = Scorer(kg)
    p = scorer.score("Who founded the company that acquired it?", seeds=seeds)
    noise = draw(st.lists(st.floats(0, 1), min_size=len(kg.facts), max_size=len(kg.facts)))
    if draw(st.booleans()):
        p.prize = np.asarray(noise, dtype=np.float64)
    budget = draw(st.integers(0, 400))
    return kg, p, budget


FAST = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@FAST
@given(problems())
def test_budget_is_never_exceeded(case: tuple[KnowledgeGraph, Problem, int]) -> None:
    kg, p, budget = case
    for m in METHODS:
        ids = select(m, p, kg, budget)
        assert total_cost(p, ids) <= budget
        assert len(ids) == len(set(ids))


@FAST
@given(problems())
def test_knapsack_never_collects_less_prize_than_topk(case: tuple[KnowledgeGraph, Problem, int]) -> None:
    kg, p, budget = case
    # same budget, so "prize per budget token" compares total prize
    assert total_prize(p, knapsack(p, kg, budget)) >= total_prize(p, topk(p, kg, budget)) - 1e-9


@FAST
@given(problems())
def test_pcst_is_connected_when_question_entities_are(case: tuple[KnowledgeGraph, Problem, int]) -> None:
    kg, p, budget = case
    if len(p.seeds) == 2 and not kg.connected(*p.seeds):
        return
    ids = pcst(p, kg, budget)
    assert is_connected(kg, ids)


@pytest.fixture(scope="module")
def real() -> tuple[World, KnowledgeGraph, Scorer]:
    w = generate(WorldConfig.quick(seed=9))
    kg = KnowledgeGraph.oracle(w)
    return w, kg, Scorer(kg)


def test_selectors_on_a_real_world(real: tuple[World, KnowledgeGraph, Scorer]) -> None:
    w, kg, scorer = real
    questions = [q for q in w.questions if q.answerable][:40]
    for q in questions:
        p = scorer.score(q.text)
        for m in METHODS:
            for b in (64, 512):
                ids = select(m, p, kg, b)
                assert total_cost(p, ids) <= b
        ids = pcst(p, kg, 256)
        if len(q.entities) == 1 or kg.connected(*q.entities[:2]):
            assert is_connected(kg, ids), q.text


def test_more_budget_never_hurts_topk_recall(real: tuple[World, KnowledgeGraph, Scorer]) -> None:
    w, kg, scorer = real
    for q in [q for q in w.questions if q.answerable][:40]:
        p = scorer.score(q.text)
        gold = {w.facts[i].key for i in q.support}
        prev = -1.0
        for b in (64, 128, 256, 512, 1024, 2048):
            got = {kg.facts[i].key for i in topk(p, kg, b)}
            r = len(gold & got) / len(gold)
            assert r >= prev - 1e-9
            prev = r


def test_unknown_method_and_zero_budget(real: tuple[World, KnowledgeGraph, Scorer]) -> None:
    _, kg, scorer = real
    p = scorer.score("Who founded nothing?")
    assert select("topk", p, kg, 0) == []
    with pytest.raises(ValueError):
        select("magic", p, kg, 64)
