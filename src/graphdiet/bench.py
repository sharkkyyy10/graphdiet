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
from graphdiet.extract import build_alias_table, extract, read_docs
from graphdiet.extract import evaluate as evaluate_extraction
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem, Scorer
from graphdiet.select import select
from graphdiet.serialize import tokens
from graphdiet.world import Question, World, WorldConfig, generate

BUDGETS = (64, 128, 256, 512, 1024, 2048)
SEED = 1

#: (MBB run name, selector, relation-biased walk)
RUNS: tuple[tuple[str, str, bool], ...] = (
    ("graphdiet:knapsack", "knapsack", True),
    ("baseline:pcst_gretriever", "pcst", True),
    ("baseline:topk", "topk", True),
    ("baseline:ppr_threshold", "ppr_threshold", True),
    ("ablation:knapsack_plain_walk", "knapsack", False),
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


def run(cfg: WorldConfig, command: str, progress: Progress | None = None) -> dict[str, Any]:
    say = progress or (lambda _: None)
    t0 = time.time()
    setup = prepare(cfg)
    say(f"world + extraction: {len(setup.kg.facts)} facts in {time.time() - t0:.1f}s")
    questions = [q for q in setup.world.questions if q.answerable]
    recall: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    exact: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_kind: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for qi, q in enumerate(questions):
        problems: dict[bool, Problem] = {b: setup.scorer.score(q.text, biased=b) for b in (True, False)}
        for name, method, biased in RUNS:
            for budget in BUDGETS:
                r = support_recall(setup, q, select(method, problems[biased], setup.kg, budget))
                recall[name][budget].append(r)
                exact[name][budget].append(1.0 if r == 1.0 else 0.0)
                by_kind[name][budget][q.kind].append(r)
        if (qi + 1) % 250 == 0:
            say(f"{qi + 1}/{len(questions)} questions, {time.time() - t0:.0f}s")
    runs = []
    for ri, (name, _, _) in enumerate(RUNS):
        points = []
        for bi, budget in enumerate(BUDGETS):
            pt = mbb.bootstrap_point(budget, recall[name][budget], seed=SEED * 10_000 + ri * 100 + bi)
            pt["exact_support"] = round(statistics.fmean(exact[name][budget]), 4)
            points.append(pt)
        runs.append({"method": name, "points": points})
    breakdown = {
        name: {
            str(b): {k: round(statistics.fmean(v), 4) for k, v in sorted(by_kind[name][b].items())}
            for b in BUDGETS
        }
        for name, _, _ in RUNS
    }
    full_docs = [full_document_tokens(setup, q) for q in questions]
    extra = {
        "questions": {"answerable": len(questions), "total": len(setup.world.questions)},
        "breakdown_by_kind": breakdown,
        "extraction": setup.extraction,
        "reference": {
            "full_documents_tokens_median": int(statistics.median(full_docs)),
            "full_documents_tokens_mean": round(statistics.fmean(full_docs), 1),
            "corpus_tokens": sum(setup.doc_tokens.values()),
        },
        "world": {"entities": len(setup.world.entities), "facts": len(setup.world.facts), "seed": cfg.seed},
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
