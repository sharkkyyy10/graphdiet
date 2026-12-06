"""From a question to the context a model sees: score, select under the budget, serialise."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Scorer
from graphdiet.select import select
from graphdiet.serialize import render_context, tokens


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


def make_context(scorer: Scorer, kg: KnowledgeGraph, question: str, method: str, budget: int) -> Context:
    problem = scorer.score(question)
    ids = sorted(select(method, problem, kg, budget))
    text = render_context(kg.facts[i].view() for i in ids)
    n = tokens(text)
    assert n <= budget, (question, method, budget, n)
    return Context(question, method, budget, ids, text, n)


def build_context(
    scorer: Scorer, kg: KnowledgeGraph, question: str, method: str, budget: int
) -> dict[str, Any]:
    return make_context(scorer, kg, question, method, budget).summary()
