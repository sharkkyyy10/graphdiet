import json
from collections import Counter

import pytest

from graphdiet.world import (
    DISTRACTORS,
    FACT_TEMPLATES,
    FUNCTIONAL_SLOTS,
    SLOTS,
    World,
    WorldConfig,
    generate,
    parse_question,
    support_reachable,
)


@pytest.fixture(scope="module")
def world() -> World:
    return generate(WorldConfig.quick(seed=3))


def test_deterministic_under_seed(world: World) -> None:
    again = generate(WorldConfig.quick(seed=3))
    assert json.dumps(again.to_json()) == json.dumps(world.to_json())
    other = generate(WorldConfig.quick(seed=4))
    assert json.dumps(other.to_json()) != json.dumps(world.to_json())


def test_full_world_matches_plan_scale() -> None:
    w = generate(WorldConfig(seed=1))
    assert len(w.entities) == 3000
    assert 10_500 <= len(w.facts) <= 13_500
    assert len(w.questions) == 2000
    assert Counter(q.kind for q in w.questions)["unanswerable"] == 500


def test_forty_templates() -> None:
    assert sum(len(t) for t in FACT_TEMPLATES.values()) + len(DISTRACTORS) == 40


def test_gold_support_exists_is_stated_and_reachable(world: World) -> None:
    for q in world.questions:
        for fid in q.support:
            f = world.facts[fid]
            assert not f.stale
            assert f.src, f"fact {fid} is never stated in a document"
        assert support_reachable(world, q), q.text
        if q.answerable:
            assert q.support and q.answer != "unknown"


def test_every_fact_is_stated_in_text(world: World) -> None:
    sentences = {s.id: s for d in world.docs for s in d.sentences}
    for f in world.facts:
        assert f.src
        for sid in f.src:
            assert f.id in sentences[sid].facts


def test_unanswerable_slots_are_truly_empty(world: World) -> None:
    index = {(f.subj, f.rel, "subj") for f in world.facts} | {(f.obj, f.rel, "obj") for f in world.facts}
    unanswerable = [q for q in world.questions if not q.answerable]
    assert len(unanswerable) == round(0.25 * len(world.questions))
    for q in unanswerable:
        assert q.answer == "unknown" and len(q.absent) == 1
        entity, slot = q.absent[0].rsplit(".", 1)
        rel, side = SLOTS[slot]
        assert (entity, rel, side) not in index


def test_conflicts_are_older_and_disagree(world: World) -> None:
    years = {s.id: d.year for d in world.docs for s in d.sentences}
    stale = [f for f in world.facts if f.stale]
    functional = [
        f for f in world.facts if not f.stale and any(SLOTS[s][0] == f.rel for s in FUNCTIONAL_SLOTS)
    ]
    assert 0.05 <= len(stale) / len(functional) <= 0.15
    for s in stale:
        assert s.conflict_of is not None
        truth = world.facts[s.conflict_of]
        assert truth.rel == s.rel and truth.key != s.key
        assert max(years[x] for x in s.src) < min(years[x] for x in truth.src)


def test_cue_rules_recover_every_question_plan(world: World) -> None:
    for q in world.questions:
        parsed = parse_question(q.text)
        assert parsed is not None, q.text
        assert parsed.chains == q.chains
        assert parsed.year == q.year


def test_cue_rules_prefer_specific_templates() -> None:
    p = parse_question("Where was the founder of the company that acquired Acme Labs born?")
    assert p is not None
    assert p.chains == [("Acme Labs", ("acquired_by", "founded_by", "born_in"))]
    assert parse_question("What is the meaning of life?") is None


def test_round_trip_through_json(world: World, tmp_path) -> None:  # type: ignore[no-untyped-def]
    world.save(tmp_path)
    again = World.load(tmp_path)
    assert json.dumps(again.to_json()) == json.dumps(world.to_json())
    assert len(list((tmp_path / "docs").glob("*.txt"))) == len(world.docs)
