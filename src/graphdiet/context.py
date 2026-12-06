"""From a question to the context a model sees: score, select under the budget, serialise.

The ``not_found`` block is computed first and its
tokens are reserved out of the budget, so the whole context, block included, never exceeds the budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from graphdiet.absence import find_absent
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem, Scorer
from graphdiet.select import select
from graphdiet.serialize import render_absence, render_context, render_facts, tokens


@dataclass(slots=True)
class Context:
    question: str
    method: str
    budget: int
    facts: list[int]
    yaml: str
    tokens: int
    absent: list[str] = field(default_factory=list)
    disputed: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {"facts": self.facts, "tokens": self.tokens, "absent": self.absent, "disputed": self.disputed}


def assemble(
    kg: KnowledgeGraph,
    problem: Problem,
    method: str,
    budget: int,
    absent: list[str] | None = None,
) -> Context:
    """Fit the blocks first (dropping any that alone exceed the budget), then select facts in what is left."""
    absent = list(absent or [])
    if tokens(render_absence(absent)) > budget:
        absent = []
    reserve = tokens(render_absence(absent))
    ids = sorted(select(method, problem, kg, budget - reserve))
    views = [kg.facts[i].view() for i in ids]
    text = render_context(views, absent)
    # the blocks are rendered after the facts, so the total can exceed facts + reserve by at most rounding
    while tokens(text) > budget and ids:
        ids.pop(min(range(len(ids)), key=lambda k: (float(problem.prize[ids[k]]), ids[k])))
        text = render_context([kg.facts[i].view() for i in ids], absent)
    n = tokens(text)
    assert n <= budget, (problem.question, method, budget, n)
    assert tokens(render_facts(kg.facts[i].view() for i in ids)) <= budget
    return Context(problem.question, method, budget, ids, text, n, absent)


def make_context(
    scorer: Scorer,
    kg: KnowledgeGraph,
    question: str,
    method: str,
    budget: int,
    *,
    absence: bool = True,
) -> Context:
    problem = scorer.score(question)
    return assemble(kg, problem, method, budget, find_absent(kg, question) if absence else None)


def build_context(
    scorer: Scorer, kg: KnowledgeGraph, question: str, method: str, budget: int
) -> dict[str, Any]:
    return make_context(scorer, kg, question, method, budget).summary()
