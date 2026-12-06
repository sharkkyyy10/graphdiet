"""Fact prizes for a question.

prize(fact) = personalised PageRank from the question's entities (teleport alpha = 0.15)
            x relation-type affinity (cue words in the question -> relations)
            x recency (temporal questions only: facts dated near the asked year score higher)

PageRank runs on the undirected entity-fact incidence graph with plain numpy power iteration. By default the
walk is relation-biased: from an entity, the walker steps into a fact with probability proportional to the
fact's relation affinity, so mass flows along the relations the question asks about (founded -> born_in)
instead of spreading evenly over every neighbour. ``biased=False`` gives the plain walk (an ablation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from graphdiet.graph import KnowledgeGraph

ALPHA = 0.15
ITERATIONS = 40
BASE_AFFINITY = 0.15

#: question cue word prefixes -> relation they point at
CUE_RELATIONS: tuple[tuple[str, str], ...] = (
    ("found", "founded"),
    ("born", "born_in"),
    ("native", "born_in"),
    ("headquarter", "located_in"),
    ("based", "located_in"),
    ("located", "located_in"),
    ("acquir", "acquired"),
    ("bought", "acquired"),
    ("buy", "acquired"),
    ("make", "makes"),
    ("made", "makes"),
    ("maker", "makes"),
    ("launch", "makes"),
    ("mentor", "mentored"),
    ("ran", "ceo_of"),
    ("run", "ceo_of"),
    ("led", "ceo_of"),
    ("lead", "ceo_of"),
    ("ceo", "ceo_of"),
    ("chief", "ceo_of"),
    ("work", "works_at"),
    ("job", "works_at"),
    ("employ", "works_at"),
    ("suppl", "supplies"),
)

FloatArray = npt.NDArray[np.float64]


def cue_relations(question: str) -> set[str]:
    words = re.findall(r"[a-z]+", question.lower())
    return {rel for w in words for prefix, rel in CUE_RELATIONS if w.startswith(prefix)}


def question_year(question: str) -> int | None:
    m = re.search(r"\b(1[89]\d\d|20\d\d)\b", question)
    return int(m.group(1)) if m else None


@dataclass(slots=True)
class Problem:
    """Everything a selector needs for one question."""

    question: str
    seeds: list[str]
    prize: FloatArray  # per graph fact, max-normalised to 1
    ppr: FloatArray  # raw PageRank mass per graph fact
    cost: npt.NDArray[np.int64]
    relations: set[str] = field(default_factory=set)
    year: int | None = None

    def pool(self, size: int) -> list[int]:
        """Candidate facts: the ``size`` highest prizes (ties broken by fact id), positive prizes only."""
        nz = np.flatnonzero(self.prize > 0)
        if nz.size == 0:
            return []
        order = np.lexsort((nz, -self.prize[nz]))
        return [int(i) for i in nz[order][:size]]


class Scorer:
    """Precomputes the incidence structure of a graph once; scores questions against it."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        self.ent_index = {e: i for i, e in enumerate(kg.entities)}
        n_e, n_f = len(kg.entities), len(kg.facts)
        self.n_e, self.n = n_e, n_e + n_f
        src: list[int] = []
        dst: list[int] = []
        for f in kg.facts:
            fi = n_e + f.id
            for ent in {f.subj, f.obj}:
                ei = self.ent_index[ent]
                src += [ei, fi]
                dst += [fi, ei]
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)
        deg = np.bincount(self.src, minlength=self.n).astype(np.float64)
        self.inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.rel = np.asarray([f.rel for f in kg.facts], dtype=object)
        self.date = np.asarray([f.date if f.date is not None else -1 for f in kg.facts], dtype=np.int64)
        self.cost = np.asarray([f.tokens for f in kg.facts], dtype=np.int64)

    def affinity(self, rels: set[str]) -> FloatArray:
        aff = np.full(len(self.rel), BASE_AFFINITY if rels else 1.0)
        for r in rels:
            aff[self.rel == r] = 1.0
        return aff

    def pagerank(self, seeds: list[str], affinity: FloatArray | None = None) -> FloatArray:
        """Personalised PageRank over entities and facts; returns the fact part.

        With ``affinity``, entity -> fact steps are weighted by the fact's affinity (relation-biased walk).
        """
        if not seeds:
            return np.zeros(self.n - self.n_e)
        if affinity is None:
            weight = self.inv_deg[self.src]
        else:
            from_entity = self.src < self.n_e
            w = np.where(from_entity, affinity[np.clip(self.dst - self.n_e, 0, None)], 1.0)
            out = np.bincount(self.src, weights=w, minlength=self.n)
            weight = np.divide(w, out[self.src], out=np.zeros_like(w), where=out[self.src] > 0)
        s = np.zeros(self.n)
        for e in seeds:
            s[self.ent_index[e]] = 1.0 / len(seeds)
        x = s.copy()
        for _ in range(ITERATIONS):
            flow = np.bincount(self.dst, weights=x[self.src] * weight, minlength=self.n)
            x = ALPHA * s + (1.0 - ALPHA) * flow
        return x[self.n_e :]

    def score(self, question: str, seeds: list[str] | None = None, biased: bool = True) -> Problem:
        if seeds is None:
            seeds = self.kg.link(question)
        seeds = [e for e in seeds if e in self.ent_index]
        rels = cue_relations(question)
        affinity = self.affinity(rels)
        ppr = self.pagerank(seeds, affinity if biased else None)
        prize = ppr * affinity
        year = question_year(question)
        if year is not None:
            dated = self.date >= 0
            recency = np.ones_like(prize)
            recency[dated] = 1.0 / (1.0 + np.abs(year - self.date[dated]) / 5.0)
            prize = prize * recency
        top = float(np.max(prize)) if prize.size else 0.0
        if top > 0:
            prize = prize / top
        return Problem(question, seeds, prize, ppr, self.cost, rels, year)
