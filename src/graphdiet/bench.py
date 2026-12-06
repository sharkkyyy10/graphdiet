"""The benchmark: answer-support recall as a function of the token budget, written as an MBB file.

Pipeline: generate the world -> write its documents -> extract a graph from the text (no oracle) ->
score and select per question -> compare the selected facts with the gold support facts.
"""

from __future__ import annotations

import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphdiet import mbb
from graphdiet.absence import find_absent
from graphdiet.config import MOONSHOT_DEFAULT
from graphdiet.context import assemble
from graphdiet.disputes import dispute_slots, render_slots
from graphdiet.extract import build_alias_table, extract, read_docs
from graphdiet.extract import evaluate as evaluate_extraction
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem, Scorer
from graphdiet.select import select
from graphdiet.serialize import render_absence, render_disputes, tokens
from graphdiet.world import FUNCTIONAL_SLOTS, SLOTS, Question, World, WorldConfig, generate

BUDGETS = (64, 128, 256, 512, 1024, 2048)
SEED = 1

#: (MBB run name, selector, relation-biased walk)
OURS = "graphdiet:knapsack"
OURS_METHOD = "knapsack"
RUNS: tuple[tuple[str, str, bool], ...] = (
    ("graphdiet:knapsack", "knapsack", True),
    ("baseline:pcst_gretriever", "pcst", True),
    ("baseline:topk", "topk", True),
    ("baseline:ppr_threshold", "ppr_threshold", True),
    ("ablation:knapsack_plain_walk", "knapsack", False),
    ("ablation:knapsack_without_blocks", "knapsack", True),
)


@dataclass(slots=True)
class Setup:
    world: World
    kg: KnowledgeGraph
    scorer: Scorer
    extraction: dict[str, float | int]
    doc_tokens: dict[str, int]
    doc_text: dict[str, str]


def prepare(cfg: WorldConfig) -> Setup:
    world = generate(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        world.save(Path(tmp))
        docs = read_docs(Path(tmp) / "docs")
        triples = extract(docs)
        kg = KnowledgeGraph.from_triples(triples, build_alias_table(docs))
    score = evaluate_extraction(((sid, f.key, f.date) for f in world.facts for sid in f.src), triples)
    doc_text = {d.id: d.text() for d in world.docs}
    doc_tokens = {k: tokens(v) for k, v in doc_text.items()}
    return Setup(world, kg, Scorer(kg), score.as_dict(), doc_tokens, doc_text)


def support_recall(setup: Setup, q: Question, ids: list[int]) -> float:
    gold = {setup.world.facts[i].key for i in q.support}
    got = {setup.kg.facts[i].key for i in ids}
    return len(gold & got) / len(gold)


def full_document_tokens(setup: Setup, q: Question) -> int:
    """Tokens of every document that names a question entity: what document-level retrieval would send."""
    return sum(n for d, n in setup.doc_tokens.items() if any(e in setup.doc_text[d] for e in q.entities))


Progress = Callable[[str], None]


def true_slots(world: World) -> dict[tuple[str, str], set[tuple[str, str, str]]]:
    """Slots the world truly fills (stale claims excluded), mapped to the keys of the facts filling them."""
    held: dict[tuple[str, str], set[tuple[str, str, str]]] = defaultdict(set)
    for f in world.true_facts():
        for slot, (rel, side) in SLOTS.items():
            if f.rel == rel:
                held[(f.subj if side == "subj" else f.obj, slot)].add(f.key)
    return dict(held)


def _points(
    values: dict[int, list[float]], seed: int, extra: dict[str, dict[int, float]] | None = None
) -> list[Any]:
    points = []
    for bi, budget in enumerate(BUDGETS):
        pt = mbb.bootstrap_point(budget, values[budget], seed=seed + bi)
        for name, per_budget in (extra or {}).items():
            pt[name] = round(per_budget[budget], 4)
        points.append(pt)
    return points


def run(cfg: WorldConfig, command: str, progress: Progress | None = None) -> dict[str, Any]:
    say = progress or (lambda _: None)
    t0 = time.time()
    setup = prepare(cfg)
    kg, world = setup.kg, setup.world
    say(f"world + extraction: {len(kg.facts)} facts in {time.time() - t0:.1f}s")
    held = true_slots(world)
    answerable = [q for q in world.questions if q.answerable]
    unanswerable = [q for q in world.questions if not q.answerable]
    recall: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    exact: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_kind: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    false_abs: dict[int, list[float]] = defaultdict(list)
    graph_keys = {f.key for f in kg.facts}
    false_slots: set[tuple[str, str]] = set()
    block_tokens: list[int] = []
    for qi, q in enumerate(answerable):
        problems: dict[bool, Problem] = {b: setup.scorer.score(q.text, biased=b) for b in (True, False)}
        absent = find_absent(kg, q.text)
        disputed = render_slots(kg, dispute_slots(kg, q.text)) if MOONSHOT_DEFAULT else None
        for name, method, biased in RUNS:
            for budget in BUDGETS:
                if name == OURS:
                    ctx = assemble(kg, problems[biased], method, budget, absent, disputed)
                    ids = ctx.facts
                    wrong = [(e, sl) for e, sl in (x.rsplit(".", 1) for x in ctx.absent) if (e, sl) in held]
                    false_slots.update(wrong)
                    false_abs[budget].append(1.0 if wrong else 0.0)
                else:
                    ids = select(method, problems[biased], kg, budget)
                r = support_recall(setup, q, ids)
                recall[name][budget].append(r)
                exact[name][budget].append(1.0 if r == 1.0 else 0.0)
                by_kind[name][budget][q.kind].append(r)
        if (qi + 1) % 250 == 0:
            say(f"{qi + 1}/{len(answerable)} answerable questions, {time.time() - t0:.0f}s")
    support: dict[int, list[float]] = defaultdict(list)
    implicit: dict[int, list[float]] = defaultdict(list)
    for q in unanswerable:
        problem = setup.scorer.score(q.text)
        absent = find_absent(kg, q.text)
        block_tokens.append(tokens(render_absence(absent)))
        entity, slot = q.absent[0].rsplit(".", 1)
        rel, side = SLOTS[slot]
        for budget in BUDGETS:
            ctx = assemble(kg, problem, OURS_METHOD, budget, absent)
            support[budget].append(1.0 if q.absent[0] in ctx.absent else 0.0)
            filled = any(
                kg.facts[i].rel == rel and (kg.facts[i].subj if side == "subj" else kg.facts[i].obj) == entity
                for i in select(OURS_METHOD, problem, kg, budget)
            )
            implicit[budget].append(0.0 if filled else 1.0)
    say(f"unanswerable questions done, {time.time() - t0:.0f}s")

    runs = []
    for ri, (name, _, _) in enumerate(RUNS):
        ex = {"exact_support": {b: statistics.fmean(exact[name][b]) for b in BUDGETS}}
        runs.append({"method": name, "points": _points(recall[name], SEED * 10_000 + ri * 100, ex)})
    ours_false = {b: statistics.fmean(false_abs[b]) for b in BUDGETS}
    implicit_false = {b: 1.0 - statistics.fmean(exact["baseline:topk"][b]) for b in BUDGETS}
    abstention = {
        "task": "unanswerable_abstention_support",
        "title": "Negative context on unanswerable questions",
        "description": (
            f"Share of the {len(unanswerable)} unanswerable questions whose context names the missing "
            "slot in not_found. The baseline counts a slot as signalled whenever the context merely lacks "
            "a fact for it; on answerable questions that same signal fires whenever a gold fact is "
            "missing (its false-absence rate), which is why silence is not evidence of absence."
        ),
        "quality_metric": "abstention_support",
        "y_label": "Abstention support",
        "budget_unit": "tokens",
        "runs": [
            {
                "method": "graphdiet:knapsack+absence",
                "points": _points(support, SEED * 20_000, {"false_absence_rate": ours_false}),
            },
            {
                "method": "baseline:implicit_absence",
                "points": _points(implicit, SEED * 20_000 + 100, {"false_absence_rate": implicit_false}),
            },
        ],
        "absence_block_tokens_median": statistics.median(block_tokens),
        "false_absence_slots": len(false_slots),
        "false_absence_slots_missed_by_extraction": sum(
            1 for slot in false_slots if not (held[slot] & graph_keys)
        ),
        "n_unanswerable": len(unanswerable),
        "n_answerable": len(answerable),
    }
    disputes_task = dispute_task(setup, say)
    breakdown = {
        name: {
            str(b): {k: round(statistics.fmean(v), 4) for k, v in sorted(by_kind[name][b].items())}
            for b in BUDGETS
        }
        for name, _, _ in RUNS
    }
    full_docs = [full_document_tokens(setup, q) for q in answerable]
    extra = {
        "questions": {"answerable": len(answerable), "total": len(world.questions)},
        "breakdown_by_kind": breakdown,
        "extraction": setup.extraction,
        "reference": {
            "full_documents_tokens_median": int(statistics.median(full_docs)),
            "full_documents_tokens_mean": round(statistics.fmean(full_docs), 1),
            "corpus_tokens": sum(setup.doc_tokens.values()),
        },
        "world": {"entities": len(world.entities), "facts": len(world.facts), "seed": cfg.seed},
        "tasks": [abstention, disputes_task],
        "moonshot_default": MOONSHOT_DEFAULT,
    }
    say(f"done in {time.time() - t0:.0f}s")
    return mbb.document(
        task="multihop_evidence_selection",
        quality_metric="answer_support_recall",
        runs=runs,
        seed=cfg.seed,
        command=command,
        extra=extra,
    )


def world_contradictions(world: World) -> dict[tuple[str, str], tuple[str, str]]:
    """(entity, slot) -> (true value, stale value) for every injected contradiction."""
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for s in world.facts:
        if not s.stale or s.conflict_of is None:
            continue
        t = world.facts[s.conflict_of]
        for slot, (rel, side) in SLOTS.items():
            if rel == t.rel and slot in FUNCTIONAL_SLOTS:
                ent = t.subj if side == "subj" else t.obj
                other = s.subj if side == "subj" else s.obj
                if ent == other:
                    out[(ent, slot)] = (
                        t.obj if side == "subj" else t.subj,
                        s.obj if side == "subj" else s.subj,
                    )
    return out


def truth_visits(world: World, index: dict[tuple[str, str], list[str]], q: Question) -> set[tuple[str, str]]:
    """(entity, slot) pairs a question's chains visit when followed through the true facts."""
    seen: set[tuple[str, str]] = set()
    for start, slots in q.chains:
        frontier = [start]
        for slot in slots:
            nxt: list[str] = []
            for e in frontier:
                seen.add((e, slot))
                nxt += index.get((e, slot), [])
            frontier = nxt
    return seen


def dispute_task(setup: Setup, say: Progress) -> dict[str, Any]:
    kg, world = setup.kg, setup.world
    contradictions = world_contradictions(world)
    index: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in world.true_facts():
        for slot, (rel, side) in SLOTS.items():
            if f.rel == rel:
                index[(f.subj if side == "subj" else f.obj, slot)].append(f.obj if side == "subj" else f.subj)
    covered: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    emitted: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_tokens: list[int] = []
    for q in world.questions:
        relevant = [k for k in sorted(truth_visits(world, index, q)) if k in contradictions]
        slots = dispute_slots(kg, q.text)
        rendered = render_slots(kg, slots)
        if rendered:
            block_tokens.append(tokens(render_disputes(rendered)))
        if not relevant and not slots:
            continue
        problem = setup.scorer.score(q.text)
        absent = find_absent(kg, q.text)
        for budget in BUDGETS:
            ctx = assemble(kg, problem, OURS_METHOD, budget, absent, rendered)
            shown = slots if ctx.disputed else {}
            chosen = [kg.facts[i] for i in select(OURS_METHOD, problem, kg, budget)]
            implicit: dict[tuple[str, str], set[str]] = defaultdict(set)
            for g in chosen:
                for slot, (rel, side) in SLOTS.items():
                    if g.rel == rel and slot in FUNCTIONAL_SLOTS:
                        implicit[(g.subj if side == "subj" else g.obj, slot)].add(
                            g.obj if side == "subj" else g.subj
                        )
            for key in relevant:
                values = set(contradictions[key])
                got = {(g.obj if SLOTS[key[1]][1] == "subj" else g.subj) for g in shown.get(key, [])}
                covered["ours"][budget].append(1.0 if values <= got else 0.0)
                covered["implicit"][budget].append(1.0 if values <= implicit.get(key, set()) else 0.0)
            for key in shown:
                emitted["ours"][budget].append(1.0 if key in contradictions else 0.0)
            for key, vals in implicit.items():
                if len(vals) >= 2:
                    emitted["implicit"][budget].append(1.0 if key in contradictions else 0.0)
    say("dispute task done")

    def precision(name: str) -> dict[int, float]:
        return {b: statistics.fmean(emitted[name][b]) if emitted[name][b] else 1.0 for b in BUDGETS}

    n_relevant = len(covered["ours"][BUDGETS[0]])
    return {
        "task": "dispute_coverage",
        "title": "Disputed context on contradicted facts",
        "description": (
            f"Share of the {n_relevant} injected contradictions on a question's chain whose context shows "
            "both conflicting values. The baseline counts a contradiction as surfaced when the plain "
            "selection happens to contain both claims. dispute_precision is the share of surfaced "
            "disputes that are real contradictions rather than extraction errors."
        ),
        "quality_metric": "dispute_coverage",
        "y_label": "Dispute coverage",
        "budget_unit": "tokens",
        "runs": [
            {
                "method": "graphdiet:knapsack+disputes",
                "points": _points(covered["ours"], SEED * 30_000, {"dispute_precision": precision("ours")}),
            },
            {
                "method": "baseline:implicit_conflict",
                "points": _points(
                    covered["implicit"], SEED * 30_000 + 100, {"dispute_precision": precision("implicit")}
                ),
            },
        ],
        "dispute_block_tokens_median": statistics.median(block_tokens) if block_tokens else 0,
        "n_contradictions_relevant": n_relevant,
        "n_injected": len(contradictions),
    }
