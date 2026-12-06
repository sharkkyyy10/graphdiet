"""Disputed context: when sources disagree about a single-valued slot, say so.

For every functional (entity, slot) a question's chains visit, if the graph holds different values from
different sources, GraphDiet emits all of them with provenance and the source's date::

    disputed:
      Acme.located_in: [{value: Kelmora, src: d3.s2, date: 2021}, {value: Zandford, src: d9.s1, date: 2024}]

Claims are ordered oldest first, so the most recent source is last. To keep the block short, entities are
written by their short name (company root, surname) wherever the graph's alias table makes it unambiguous,
as in ``Brightline.ceo``; otherwise in full.
"""

from __future__ import annotations

from typing import Any

from graphdiet.absence import value_of, walk
from graphdiet.graph import GFact, KnowledgeGraph
from graphdiet.world import FUNCTIONAL_SLOTS


def short_name(kg: KnowledgeGraph, name: str) -> str:
    """The shortest alias that the graph maps to ``name`` alone, else ``name``."""
    parts = name.split()
    if len(parts) < 2:
        return name
    for alias in (" ".join(parts[:-1]), parts[-1]):
        if kg.aliases.get(alias) == {name}:
            return alias
    return name


DisputeSlots = dict[tuple[str, str], list[GFact]]


def dispute_slots(kg: KnowledgeGraph, question: str) -> DisputeSlots:
    """Functional (entity, slot) pairs on the question's chains that hold different values from different
    sources, with their claims ordered oldest first."""
    out: dict[tuple[str, str], list[GFact]] = {}
    for entity, slot, facts in walk(kg, question):
        if slot not in FUNCTIONAL_SLOTS or len(facts) < 2:
            continue
        if len({value_of(f, slot) for f in facts}) < 2 or len({f.doc for f in facts}) < 2:
            continue
        out[(entity, slot)] = sorted(facts, key=lambda f: (f.asof, value_of(f, slot), f.src))
    return out


def render_slots(
    kg: KnowledgeGraph, slots: dict[tuple[str, str], list[GFact]]
) -> dict[str, list[dict[str, Any]]]:
    return {
        f"{short_name(kg, entity)}.{slot}": [
            {"value": short_name(kg, value_of(f, slot)), "src": f.src, "date": f.asof} for f in claims
        ]
        for (entity, slot), claims in slots.items()
    }


def find_disputes(kg: KnowledgeGraph, question: str) -> dict[str, list[dict[str, Any]]]:
    return render_slots(kg, dispute_slots(kg, question))
