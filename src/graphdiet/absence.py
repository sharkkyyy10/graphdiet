"""Negative context ("known unknowns").

Retrieval tells a model what is known; it never says what was searched for and is absent. GraphDiet parses
the question with the cue-to-slot rules (:func:`graphdiet.world.parse_question`), follows each implied chain
of (entity, slot) steps through the graph, and lists every slot for which the graph holds no fact::

    not_found: [Brightline Systems.founded_by]

The list is deterministic (sorted), costs a few tokens, and is reserved out of the budget before selection.
"""

from __future__ import annotations

from collections.abc import Iterator

from graphdiet.graph import GFact, KnowledgeGraph
from graphdiet.world import SLOTS, parse_question


def slot_facts(kg: KnowledgeGraph, entity: str, slot: str) -> list[GFact]:
    """Facts that fill ``entity.slot`` (several when sources disagree)."""
    rel, side = SLOTS[slot]
    return [
        f
        for f in kg.neighbours(entity)
        if f.rel == rel and ((side == "subj" and f.subj == entity) or (side == "obj" and f.obj == entity))
    ]


def value_of(f: GFact, slot: str) -> str:
    return f.obj if SLOTS[slot][1] == "subj" else f.subj


def slot_values(kg: KnowledgeGraph, entity: str, slot: str) -> list[str]:
    return sorted({value_of(f, slot) for f in slot_facts(kg, entity, slot)})


def _link(kg: KnowledgeGraph, mention: str) -> str:
    if mention in kg.kinds:
        return mention
    linked = kg.link(mention)
    return linked[0] if linked else mention


def walk(kg: KnowledgeGraph, question: str) -> Iterator[tuple[str, str, list[GFact]]]:
    """Every (entity, slot) the question's chains visit, with the facts that fill it.

    Chains branch over every value the graph holds, so disputed values are followed too.
    """
    parsed = parse_question(question)
    if parsed is None:
        return
    seen: set[tuple[str, str]] = set()
    for mention, slots in parsed.chains:
        frontier = [_link(kg, mention)]
        for slot in slots:
            nxt: set[str] = set()
            for entity in frontier:
                facts = slot_facts(kg, entity, slot)
                if (entity, slot) not in seen:
                    seen.add((entity, slot))
                    yield entity, slot, facts
                nxt |= {value_of(f, slot) for f in facts}
            frontier = sorted(nxt)
            if not frontier:
                break


def find_absent(kg: KnowledgeGraph, question: str) -> list[str]:
    """Every slot the question implies that the graph cannot fill, as ``Entity.slot``."""
    return sorted(f"{entity}.{slot}" for entity, slot, facts in walk(kg, question) if not facts)
