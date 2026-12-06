"""Compact, stable YAML for a selected subgraph, plus the one token estimator used everywhere.

Facts are grouped under the entity they describe::

    Acme Corp:
      founded: {by: Ada Lin, year: 2011, src: d17.s3}

Every fact carries ``src`` (document and sentence id), so answers can cite their evidence.
"""

from __future__ import annotations

import functools
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

#: relation -> (side the fact is filed under, YAML key, {fact field: YAML field})
REL_VIEW: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "born_in": ("subj", "born_in", (("obj", "in"),)),
    "works_at": ("subj", "works_at", (("obj", "org"), ("date", "since"))),
    "mentored": ("obj", "mentored_by", (("subj", "by"),)),
    "founded": ("obj", "founded", (("subj", "by"), ("date", "year"))),
    "ceo_of": ("obj", "ceo", (("subj", "who"), ("date", "from"))),
    "located_in": ("subj", "located_in", (("obj", "in"),)),
    "acquired": ("obj", "acquired", (("subj", "by"), ("date", "year"))),
    "supplies": ("subj", "supplies", (("obj", "to"),)),
    "makes": ("obj", "made_by", (("subj", "by"), ("date", "year"))),
}

_UNSAFE = set(":#,[]{}&*!|>'\"%@`")


def tokens(text: str) -> int:
    """The token estimator used everywhere in GraphDiet: characters divided by four, rounded up."""
    return math.ceil(len(text) / 4)


def scalar(value: object) -> str:
    """Render a YAML scalar, plain when that round-trips, otherwise as a double-quoted string."""
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, int):
        return str(value)
    return _scalar_str(str(value))


@functools.lru_cache(maxsize=65_536)
def _scalar_str(s: str) -> str:
    if s and not (set(s) & _UNSAFE) and s == s.strip():
        try:
            if yaml.safe_load(s) == s:
                return s
        except yaml.YAMLError:
            pass
    return json.dumps(s)


@dataclass(frozen=True, slots=True)
class FactView:
    """The fields of a fact that serialisation needs."""

    subj: str
    rel: str
    obj: str
    date: int | None
    src: str


def anchor_of(f: FactView) -> str:
    return f.subj if REL_VIEW[f.rel][0] == "subj" else f.obj


def fact_body(f: FactView) -> str:
    fields = []
    for attr, name in REL_VIEW[f.rel][2]:
        v = getattr(f, attr)
        if v is not None:
            fields.append(f"{name}: {scalar(v)}")
    fields.append(f"src: {scalar(f.src)}")
    return "{" + ", ".join(fields) + "}"


def _sort_key(f: FactView) -> tuple[str, str]:
    """Within an entity: by YAML key, then by the rendered body (mirrored exactly by the site)."""
    return (REL_VIEW[f.rel][1], fact_body(f))


def fact_yaml(f: FactView) -> str:
    """A fact on its own, with its entity header. Its token count is the fact's cost."""
    return f"{scalar(anchor_of(f))}:\n  {REL_VIEW[f.rel][1]}: {fact_body(f)}\n"


def fact_cost(f: FactView) -> int:
    return tokens(fact_yaml(f))


def render_facts(facts: Iterable[FactView]) -> str:
    """Group facts by entity in a stable order. Never longer than the facts rendered one by one."""
    grouped: dict[str, list[FactView]] = defaultdict(list)
    for f in facts:
        grouped[anchor_of(f)].append(f)
    lines: list[str] = []
    for ent in sorted(grouped):
        lines.append(f"{scalar(ent)}:")
        by_key: dict[str, list[FactView]] = defaultdict(list)
        for f in sorted(grouped[ent], key=_sort_key):
            by_key[REL_VIEW[f.rel][1]].append(f)
        for key in sorted(by_key):
            items = by_key[key]
            if len(items) == 1:
                lines.append(f"  {key}: {fact_body(items[0])}")
            else:
                lines.append(f"  {key}:")
                lines.extend(f"  - {fact_body(f)}" for f in items)
    return "\n".join(lines) + "\n" if lines else ""


def render_absence(slots: Sequence[str]) -> str:
    if not slots:
        return ""
    return "not_found: [" + ", ".join(scalar(s) for s in slots) + "]\n"


def render_disputes(disputes: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    if not disputes:
        return ""
    lines = ["disputed:"]
    for slot in sorted(disputes):
        claims = ", ".join(
            "{" + ", ".join(f"{k}: {scalar(v)}" for k, v in claim.items()) + "}" for claim in disputes[slot]
        )
        lines.append(f"  {scalar(slot)}: [{claims}]")
    return "\n".join(lines) + "\n"


def render_context(
    facts: Iterable[FactView],
    absent: Sequence[str] = (),
    disputes: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> str:
    return render_facts(facts) + render_absence(absent) + render_disputes(disputes or {})
