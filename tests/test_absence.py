import statistics

from hypothesis import given, settings
from hypothesis import strategies as st

from graphdiet.absence import find_absent, slot_values
from graphdiet.bench import true_slots
from graphdiet.context import make_context
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Scorer
from graphdiet.serialize import render_absence, tokens
from graphdiet.world import World, WorldConfig, generate

WORLD: World = generate(WorldConfig.quick(seed=21))
KG = KnowledgeGraph.oracle(WORLD)
HELD = true_slots(WORLD)
ANSWERABLE = [q for q in WORLD.questions if q.answerable]
UNANSWERABLE = [q for q in WORLD.questions if not q.answerable]


@settings(max_examples=200, deadline=None)
@given(st.sampled_from(ANSWERABLE))
def test_no_false_absences_on_answerable_questions(q: object) -> None:
    for slot in find_absent(KG, q.text):  # type: ignore[attr-defined]
        entity, name = slot.rsplit(".", 1)
        assert (entity, name) not in HELD, (q.text, slot)  # type: ignore[attr-defined]


def test_every_unanswerable_question_gets_its_absent_slot() -> None:
    for q in UNANSWERABLE:
        assert q.absent[0] in find_absent(KG, q.text), q.text


def test_absence_blocks_are_cheap() -> None:
    costs = [tokens(render_absence(find_absent(KG, q.text))) for q in UNANSWERABLE]
    assert statistics.median(costs) <= 24


def test_absence_block_appears_in_context_and_fits() -> None:
    scorer = Scorer(KG)
    q = UNANSWERABLE[0]
    for budget in (32, 64, 256):
        ctx = make_context(scorer, KG, q.text, "knapsack", budget)
        assert ctx.tokens <= budget
        assert f"not_found: [{q.absent[0]}" in ctx.yaml or ctx.absent == []
    assert make_context(scorer, KG, q.text, "knapsack", 256).absent == find_absent(KG, q.text)
    assert make_context(scorer, KG, q.text, "knapsack", 256, absence=False).absent == []


def test_unparsed_questions_get_no_absence_block() -> None:
    assert find_absent(KG, "Tell me something interesting.") == []


def test_slot_values_follow_the_slot_direction() -> None:
    f = next(f for f in KG.facts if f.rel == "founded")
    assert f.subj in slot_values(KG, f.obj, "founded_by")
    assert slot_values(KG, f.subj, "founded_by") == [] or f.subj in KG.kinds
