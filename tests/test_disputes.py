import statistics
from collections import defaultdict

from graphdiet.bench import truth_visits, world_contradictions
from graphdiet.context import make_context
from graphdiet.disputes import dispute_slots, find_disputes, short_name
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Scorer
from graphdiet.serialize import render_disputes, tokens
from graphdiet.world import SLOTS, World, WorldConfig, generate

WORLD: World = generate(WorldConfig.quick(seed=31))
KG = KnowledgeGraph.oracle(WORLD)
CONTRADICTIONS = world_contradictions(WORLD)
INDEX: dict[tuple[str, str], list[str]] = defaultdict(list)
for f in WORLD.true_facts():
    for slot, (rel, side) in SLOTS.items():
        if f.rel == rel:
            INDEX[(f.subj if side == "subj" else f.obj, slot)].append(f.obj if side == "subj" else f.subj)


def test_every_relevant_contradiction_is_disputed() -> None:
    checked = 0
    for q in WORLD.questions:
        slots = dispute_slots(KG, q.text)
        for key in truth_visits(WORLD, INDEX, q):
            if key in CONTRADICTIONS:
                checked += 1
                side = SLOTS[key[1]][1]
                values = {f.obj if side == "subj" else f.subj for f in slots.get(key, [])}
                assert set(CONTRADICTIONS[key]) <= values, (q.text, key)
    assert checked > 10


def test_no_false_disputes_on_consistent_facts() -> None:
    for q in WORLD.questions:
        for key in dispute_slots(KG, q.text):
            assert key in CONTRADICTIONS, (q.text, key)


def test_dispute_blocks_are_cheap() -> None:
    costs = [tokens(render_disputes(b)) for b in (find_disputes(KG, q.text) for q in WORLD.questions) if b]
    assert costs and statistics.median(costs) <= 32


def test_claims_are_dated_oldest_first_and_cite_sources() -> None:
    for q in WORLD.questions:
        for claims in find_disputes(KG, q.text).values():
            dates = [c["date"] for c in claims]
            assert dates == sorted(dates)
            assert all(str(c["src"]).startswith("d") for c in claims)


def test_short_names_are_unambiguous() -> None:
    for name in list(KG.kinds)[:500]:
        short = short_name(KG, name)
        assert short == name or KG.aliases.get(short) == {name}


def test_disputes_flag_controls_the_block(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    scorer = Scorer(KG)
    q = next(q for q in WORLD.questions if find_disputes(KG, q.text))
    monkeypatch.setenv("MOONSHOT", "1")
    on = make_context(scorer, KG, q.text, "knapsack", 512)
    assert on.disputed and "disputed:" in on.yaml and on.tokens <= 512
    monkeypatch.setenv("MOONSHOT", "0")
    off = make_context(scorer, KG, q.text, "knapsack", 512)
    assert not off.disputed and "disputed:" not in off.yaml
