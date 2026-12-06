"""From a question to the context a model sees: score, select under the budget, serialise.

The ``not_found`` block (and, with the moonshot flag, the ``disputed`` block) is fitted first and its tokens
are reserved out of the budget, so the whole context, blocks included, never exceeds the budget.

Two rules keep the disputed block from crowding out evidence:

* it may use at most ``DISPUTE_SHARE`` of the budget (disputes with the most claims are dropped first), so a
  64-token context keeps its room for the facts that answer the question;
* a claim whose fact has no date of its own is fully stated in the block (value, source, source date), so
  that fact is not repeated among the selected facts and its tokens go to the next-best fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from graphdiet.absence import find_absent
from graphdiet.config import moonshot_enabled
from graphdiet.disputes import DisputeSlots, dispute_slots, render_slots
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem, Scorer
from graphdiet.select import select
from graphdiet.serialize import render_absence, render_context, render_disputes, render_facts, tokens

#: largest share of the budget the disputed block may take (tuned on the seed-2 world)
DISPUTE_SHARE = 0.35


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
    #: facts stated in full by the disputed block instead of a fact line
    covered: list[int] = field(default_factory=list)
    disputed_slots: DisputeSlots = field(default_factory=dict)

    @property
    def evidence(self) -> list[int]:
        """Every fact the context states: the fact lines plus the facts the disputed block spells out."""
        return sorted(set(self.facts) | set(self.covered))

    def summary(self) -> dict[str, Any]:
        return {
            "facts": self.facts,
            "covered": self.covered,
            "tokens": self.tokens,
            "absent": self.absent,
            "disputed": self.disputed,
        }


def fit_disputes(kg: KnowledgeGraph, slots: DisputeSlots, room: int) -> DisputeSlots:
    """Drop disputes (largest first) until the block fits in ``room`` tokens."""
    kept = dict(slots)
    while kept and tokens(render_disputes(render_slots(kg, kept))) > room:
        kept.pop(max(kept, key=lambda k: (len(kept[k]), k)))
    return kept


def assemble(
    kg: KnowledgeGraph,
    problem: Problem,
    method: str,
    budget: int,
    absent: list[str] | None = None,
    disputes: DisputeSlots | None = None,
) -> Context:
    """Fit the blocks first, then select facts in what is left."""
    absent = list(absent or [])
    if tokens(render_absence(absent)) > budget:
        absent = []
    reserve_absent = tokens(render_absence(absent))
    room = min(int(DISPUTE_SHARE * budget), budget - reserve_absent)
    slots = fit_disputes(kg, disputes or {}, room)
    disputed = render_slots(kg, slots)
    reserve = reserve_absent + tokens(render_disputes(disputed))
    covered = sorted({f.id for claims in slots.values() for f in claims if f.date is None})
    if covered:  # already stated by the block: no need to spend a fact line on them
        prize = problem.prize
        problem.prize = prize.copy()
        problem.prize[np.asarray(covered, dtype=np.int64)] = 0.0
        try:
            ids = sorted(select(method, problem, kg, budget - reserve))
        finally:
            problem.prize = prize
        ids = [i for i in ids if i not in set(covered)]
    else:
        ids = sorted(select(method, problem, kg, budget - reserve))
    text = render_context([kg.facts[i].view() for i in ids], absent, disputed)
    # the blocks are rendered after the facts, so the total can exceed facts + reserve by at most rounding
    while tokens(text) > budget and ids:
        ids.pop(min(range(len(ids)), key=lambda k: (float(problem.prize[ids[k]]), ids[k])))
        text = render_context([kg.facts[i].view() for i in ids], absent, disputed)
    n = tokens(text)
    assert n <= budget, (problem.question, method, budget, n)
    assert tokens(render_facts(kg.facts[i].view() for i in ids)) <= budget
    return Context(problem.question, method, budget, ids, text, n, absent, disputed, covered, slots)


def make_context(
    scorer: Scorer,
    kg: KnowledgeGraph,
    question: str,
    method: str,
    budget: int,
    *,
    absence: bool = True,
    disputes: bool | None = None,
) -> Context:
    """The full context. ``disputes`` defaults to the MOONSHOT flag."""
    problem = scorer.score(question)
    show_disputes = moonshot_enabled() if disputes is None else disputes
    return assemble(
        kg,
        problem,
        method,
        budget,
        find_absent(kg, question) if absence else None,
        dispute_slots(kg, question) if show_disputes else None,
    )


def build_context(
    scorer: Scorer, kg: KnowledgeGraph, question: str, method: str, budget: int
) -> dict[str, Any]:
    return make_context(scorer, kg, question, method, budget).summary()
