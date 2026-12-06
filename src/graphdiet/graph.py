"""The knowledge graph: entity nodes and fact nodes in a ``networkx.MultiDiGraph``.

Each extracted statement becomes a fact node ``f:<id>`` with ``{relation, subj, obj, date, source_doc,
sentence_id, asof, tokens}``, linked ``e:<subject> -> f:<id> -> e:<object>``. ``tokens`` is the YAML cost
of the fact (see :func:`graphdiet.serialize.fact_cost`), the same estimator used for every budget.
"""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from graphdiet.extract import KINDS, Triple, build_alias_table, extract, read_docs
from graphdiet.serialize import FactView, fact_cost
from graphdiet.world import World


@dataclass(frozen=True, slots=True)
class GFact:
    id: int
    subj: str
    rel: str
    obj: str
    date: int | None
    src: str  # sentence id, e.g. d17.s3
    doc: str
    asof: int  # year of the source document
    tokens: int

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subj, self.rel, self.obj)

    def view(self) -> FactView:
        return FactView(self.subj, self.rel, self.obj, self.date, self.src)


class KnowledgeGraph:
    def __init__(self, facts: Sequence[GFact], kinds: dict[str, str], aliases: dict[str, set[str]]) -> None:
        self.facts: list[GFact] = list(facts)
        self.kinds = kinds
        self.aliases = aliases
        self.entities: list[str] = sorted(kinds)
        self.by_entity: dict[str, list[int]] = defaultdict(list)
        for f in self.facts:
            self.by_entity[f.subj].append(f.id)
            if f.obj != f.subj:
                self.by_entity[f.obj].append(f.id)
        self._names = sorted(set(self.entities) | set(aliases), key=lambda s: (-len(s), s))
        self._name_re = (
            re.compile(r"\b(" + "|".join(re.escape(n) for n in self._names) + r")\b") if self._names else None
        )

    # ---- construction
    @staticmethod
    def from_triples(triples: Iterable[Triple], aliases: dict[str, set[str]] | None = None) -> KnowledgeGraph:
        facts: list[GFact] = []
        kinds: dict[str, str] = {}
        for t in triples:
            sk, ok = KINDS[t.rel]
            kinds.setdefault(t.subj, sk)
            kinds.setdefault(t.obj, ok)
            view = FactView(t.subj, t.rel, t.obj, t.date, t.sentence_id)
            facts.append(
                GFact(
                    len(facts),
                    t.subj,
                    t.rel,
                    t.obj,
                    t.date,
                    t.sentence_id,
                    t.doc_id,
                    t.doc_year,
                    fact_cost(view),
                )
            )
        return KnowledgeGraph(facts, kinds, aliases or {})

    @staticmethod
    def build(docs_dir: Path) -> KnowledgeGraph:
        docs = read_docs(docs_dir)
        return KnowledgeGraph.from_triples(extract(docs), build_alias_table(docs))

    @staticmethod
    def oracle(world: World) -> KnowledgeGraph:
        """Graph of the world's own statements (perfect extraction), for tests and upper bounds."""
        years = {s.id: d.year for d in world.docs for s in d.sentences}
        triples = [
            Triple(f.subj, f.rel, f.obj, f.date, sid, sid.split(".")[0], years[sid])
            for f in world.facts
            for sid in f.src
        ]
        triples.sort(key=lambda t: (int(t.doc_id[1:]), int(t.sentence_id.split(".s")[1])))
        aliases: dict[str, set[str]] = defaultdict(set)
        for e in world.entities.values():
            if e.short:
                aliases[e.short].add(e.name)
        return KnowledgeGraph.from_triples(triples, dict(aliases))

    # ---- persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump((self.facts, self.kinds, self.aliases), fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> KnowledgeGraph:
        with path.open("rb") as fh:
            facts, kinds, aliases = pickle.load(fh)
        return KnowledgeGraph(facts, kinds, aliases)

    # ---- views
    def to_networkx(self) -> nx.MultiDiGraph[str]:
        g: nx.MultiDiGraph[str] = nx.MultiDiGraph()
        for e in self.entities:
            g.add_node(f"e:{e}", kind="entity", type=self.kinds[e])
        for f in self.facts:
            g.add_node(
                f"f:{f.id}",
                kind="fact",
                relation=f.rel,
                subj=f.subj,
                obj=f.obj,
                date=f.date,
                source_doc=f.doc,
                sentence_id=f.src,
                asof=f.asof,
                tokens=f.tokens,
            )
            g.add_edge(f"e:{f.subj}", f"f:{f.id}", key="subj")
            g.add_edge(f"f:{f.id}", f"e:{f.obj}", key="obj")
        return g

    def neighbours(self, entity: str) -> list[GFact]:
        return [self.facts[i] for i in self.by_entity.get(entity, [])]

    def link(self, text: str) -> list[str]:
        """Alias matcher: entities named in ``text``, longest match first, in order of appearance."""
        if self._name_re is None:
            return []
        out: list[str] = []
        for m in self._name_re.finditer(text):
            name = m.group(1)
            if name in self.kinds:
                hit: str | None = name
            else:
                cands = sorted(self.aliases.get(name, set()) & set(self.kinds))
                hit = cands[0] if len(cands) == 1 else None
            if hit and hit not in out:
                out.append(hit)
        return out

    def connected(self, a: str, b: str) -> bool:
        seen, stack = {a}, [a]
        while stack:
            cur = stack.pop()
            if cur == b:
                return True
            for f in self.neighbours(cur):
                for nxt in (f.subj, f.obj):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        return False

    def stats(self) -> dict[str, int]:
        return {"entities": len(self.entities), "facts": len(self.facts)}
