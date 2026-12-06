"""README results, rendered from the committed MBB file so that every number in the README is measured.

``graphdiet report`` rewrites the block between the markers below; a test fails if the README drifts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

START = "<!-- results:start -->"
END = "<!-- results:end -->"

LABELS = {
    "graphdiet:knapsack": "knapsack + blocks (ours)",
    "ablation:knapsack_without_blocks": "knapsack, no blocks (ablation)",
    "baseline:pcst_gretriever": "PCST (G-Retriever)",
    "baseline:topk": "top-k",
    "baseline:ppr_threshold": "PPR threshold",
    "ablation:knapsack_plain_walk": "knapsack, plain walk (ablation)",
    "graphdiet:knapsack+absence": "knapsack + not_found (ours)",
    "baseline:implicit_absence": "implicit absence",
    "graphdiet:knapsack+disputes": "knapsack + disputed (ours)",
    "baseline:implicit_conflict": "implicit conflict",
}


def _label(method: str) -> str:
    return LABELS.get(method, method)


def _table(task: dict[str, Any], extra: str | None = None) -> list[str]:
    budgets = [p["budget"] for p in task["runs"][0]["points"]]
    lines = ["| Method | " + " | ".join(str(b) for b in budgets) + " |"]
    lines.append("|---|" + "---:|" * len(budgets))
    for run in task["runs"]:
        cells = []
        for p in run["points"]:
            cell = f"{p['quality']:.3f}"
            if extra:
                cell += f" ({p[extra]:.3f})"
            cells.append(cell)
        lines.append(f"| {_label(run['method'])} | " + " | ".join(cells) + " |")
    return lines


def results_markdown(doc: dict[str, Any]) -> str:
    n = doc["questions"]["answerable"]
    out = [
        f"Measured on the seed-{doc['environment']['seed']} world by `{doc['generated_by']}` "
        f"({doc['world']['entities']} entities, {doc['world']['facts']} facts). "
        "Budgets are in tokens (characters / 4); cells are means, 95% bootstrap intervals are in the file.",
        "",
        f"**Answer-support recall** ({n} answerable questions; share of gold support facts in the context):",
        "",
        *_table(doc),
        "",
    ]
    kinds = doc["breakdown_by_kind"]
    names = ["graphdiet:knapsack", "baseline:pcst_gretriever", "baseline:topk"]
    kind_names = sorted(kinds[names[0]]["64"])
    out += [
        "**At 64 tokens, by question kind:**",
        "",
        "| Method | " + " | ".join(kind_names) + " |",
        "|---|" + "---:|" * len(kind_names),
        *[
            f"| {_label(m)} | " + " | ".join(f"{kinds[m]['64'][k]:.3f}" for k in kind_names) + " |"
            for m in names
        ],
        "",
    ]
    for task in doc.get("tasks", []):
        if task["task"] == "unanswerable_abstention_support":
            wrong, missed = task["false_absence_slots"], task["false_absence_slots_missed_by_extraction"]
            if wrong == 1:
                cause_text = (
                    "The one slot wrongly reported absent comes from a fact the extractor missed or "
                    "attached to the wrong entity."
                    if missed == 1
                    else "One slot was wrongly reported absent."
                )
            else:
                lead = "Every one" if wrong == missed else f"{missed}"
                cause_text = (
                    f"{lead} of the {wrong} slots wrongly reported absent comes from a fact the extractor "
                    "missed or attached to the wrong entity."
                )
            out += [
                f"**Negative context** ({task['n_unanswerable']} unanswerable questions; abstention support, "
                "false-absence rate on answerable questions in brackets):",
                "",
                *_table(task, "false_absence_rate"),
                "",
                f"Median `not_found` block: {task['absence_block_tokens_median']:g} tokens. {cause_text}",
                "",
            ]
        if task["task"] == "dispute_coverage":
            out += [
                f"**Disputed context** ({task['n_contradictions_relevant']} injected contradictions on a "
                "question's chain; coverage, dispute precision in brackets):",
                "",
                *_table(task, "dispute_precision"),
                "",
                f"Median `disputed` block: {task['dispute_block_tokens_median']:g} tokens.",
                "",
            ]
    ex = doc["extraction"]
    ref = doc["reference"]
    out += [
        f"Extraction against ground truth: precision {ex['precision']:.4f}, recall {ex['recall']:.4f} "
        f"({ex['gold']} statements). The documents that name a question's entities hold a median of "
        f"{ref['full_documents_tokens_median']} tokens; the whole corpus holds {ref['corpus_tokens']}.",
    ]
    return "\n".join(out)


def update_readme(readme: Path, mbb_path: Path) -> bool:
    """Rewrite the results block. Returns True when the file changed."""
    text = readme.read_text(encoding="utf-8")
    block = results_markdown(json.loads(mbb_path.read_text(encoding="utf-8")))
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{block}\n{END}{tail}"
    if new != text:
        readme.write_text(new, encoding="utf-8")
        return True
    return False
