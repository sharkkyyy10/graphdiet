"""Data for the site's interactive figure: a laid-out subgraph and showcase selections.

Writes one JSON file with
* ``nodes`` (about 300 entities, positions from a seeded force layout) and ``edges`` (facts between them),
* ``facts``: every fact any showcase selection uses, pre-rendered as its YAML line,
* ``questions``: 12 showcase questions, each with its gold facts and, per method and budget, the selected
  fact ids and the exact token count of the rendered context.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from graphdiet.bench import BUDGETS, Setup, prepare
from graphdiet.context import build_context
from graphdiet.rand import rng
from graphdiet.select import METHODS
from graphdiet.serialize import REL_VIEW, anchor_of, fact_body, scalar
from graphdiet.world import Question, WorldConfig

N_NODES = 300
N_QUESTIONS = 12
SHOWCASE_MIX = {
    "disputed": 1,
    "2hop": 2,
    "3hop": 3,
    "comparison": 2,
    "temporal": 2,
    "1hop": 1,
    "unanswerable": 1,
}


def _layout(n: int, edges: list[tuple[int, int]], seed: int, iterations: int = 400) -> np.ndarray:
    """Fruchterman-Reingold with a cooling schedule; deterministic for a seed."""
    pos = rng(seed).random((n, 2))
    k = 1.0 / np.sqrt(n)
    src = np.asarray([a for a, _ in edges], dtype=np.int64)
    dst = np.asarray([b for _, b in edges], dtype=np.int64)
    temp = 0.1
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(delta, axis=-1), 1e-3)
        disp = (delta / dist[..., None] * (k * k / dist)[..., None]).sum(axis=1)
        if len(edges):
            d = pos[src] - pos[dst]
            dl = np.maximum(np.linalg.norm(d, axis=1), 1e-3)
            pull = d * (dl / k)[:, None]
            np.add.at(disp, src, -pull)
            np.add.at(disp, dst, pull)
        disp += (0.5 - pos) * 0.05  # gentle gravity keeps components on screen
        length = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        temp *= 0.985
    pos -= pos.min(axis=0)
    pos /= np.maximum(pos.max(axis=0), 1e-9)
    return pos


def _pick_questions(setup: Setup) -> list[tuple[Question, dict[str, dict[int, dict[str, Any]]]]]:
    by_kind: dict[str, list[tuple[float, Question, dict[str, dict[int, dict[str, Any]]]]]] = defaultdict(list)
    for q in setup.world.questions[:600]:
        if q.kind not in SHOWCASE_MIX:
            continue
        sels = {m: {b: build_context(setup.scorer, setup.kg, q.text, m, b) for b in BUDGETS} for m in METHODS}
        a, c = set(sels["topk"][128]["facts"]), set(sels["pcst"][128]["facts"])
        divergence = 1.0 - len(a & c) / max(1, len(a | c))
        bucket = "disputed" if sels["knapsack"][256]["disputed"] and q.answerable else q.kind
        by_kind[bucket].append((divergence, q, sels))
    picked: list[tuple[Question, dict[str, dict[int, dict[str, Any]]]]] = []
    for kind, n in SHOWCASE_MIX.items():
        ranked = sorted(by_kind[kind], key=lambda t: (-t[0], int(t[1].id[1:])))
        picked += [(q, s) for _, q, s in ranked[:n]]
    return picked


def build(cfg: WorldConfig) -> dict[str, Any]:
    setup = prepare(cfg)
    kg, world = setup.kg, setup.world
    picked = _pick_questions(setup)
    gold_ids: dict[str, list[int]] = {}
    for q, _ in picked:
        keys = {world.facts[i].key for i in q.support}
        gold_ids[q.id] = sorted(f.id for f in kg.facts if f.key in keys)
    # nodes: question entities first, then entities by how often the showcase selections touch them
    weight: dict[str, float] = defaultdict(float)
    must: list[str] = []
    for q, sels in picked:
        must += [e for e in q.entities if e in kg.kinds]
        for fid in gold_ids[q.id]:
            must += [kg.facts[fid].subj, kg.facts[fid].obj]
        for per_method in sels.values():
            for b, ctx in per_method.items():
                for fid in ctx["facts"]:
                    w = 4096 / b
                    weight[kg.facts[fid].subj] += w
                    weight[kg.facts[fid].obj] += w
    names = list(dict.fromkeys(must))
    for name, _ in sorted(weight.items(), key=lambda t: (-t[1], t[0])):
        if len(names) >= N_NODES:
            break
        if name not in names:
            names.append(name)
    index = {n: i for i, n in enumerate(names)}
    edge_facts = sorted(f.id for f in kg.facts if f.subj in index and f.obj in index and f.subj != f.obj)
    pos = _layout(
        len(names), [(index[kg.facts[i].subj], index[kg.facts[i].obj]) for i in edge_facts], cfg.seed
    )
    used: set[int] = set(edge_facts)
    questions = []
    for q, sels in picked:
        selections: dict[str, dict[str, Any]] = {}
        for m, per_budget in sels.items():
            selections[m] = {str(b): ctx for b, ctx in per_budget.items()}
            for ctx in per_budget.values():
                used |= set(ctx["facts"]) | set(ctx["covered"])
        used |= set(gold_ids[q.id])
        questions.append(
            {
                "id": q.id,
                "kind": q.kind,
                "text": q.text,
                "answer": q.answer,
                "entities": q.entities,
                "gold": gold_ids[q.id],
                "gold_missing": len(q.support) - len({kg.facts[i].key for i in gold_ids[q.id]}),
                "absent": q.absent,
                "selections": selections,
            }
        )
    facts = {}
    for fid in sorted(used):
        f = kg.facts[fid]
        facts[str(fid)] = {
            "s": f.subj,
            "o": f.obj,
            "rel": f.rel,
            "anchor": scalar(anchor_of(f.view())),
            "key": REL_VIEW[f.rel][1],
            "body": fact_body(f.view()),
            "tokens": f.tokens,
        }
    return {
        "version": 1,
        "seed": cfg.seed,
        "budgets": list(BUDGETS),
        "methods": list(METHODS),
        "nodes": [
            {"id": n, "kind": kg.kinds[n], "x": round(float(pos[i, 0]), 4), "y": round(float(pos[i, 1]), 4)}
            for i, n in enumerate(names)
        ],
        "edges": [{"f": i, "s": index[kg.facts[i].subj], "t": index[kg.facts[i].obj]} for i in edge_facts],
        "facts": facts,
        "questions": questions,
    }


def write(cfg: WorldConfig, out: Path) -> dict[str, Any]:
    data = build(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return data
