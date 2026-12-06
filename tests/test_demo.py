import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = json.loads((ROOT / "site" / "public" / "data" / "demo-graph.json").read_text())


def test_demo_shape() -> None:
    assert len(DEMO["nodes"]) == 300
    assert len(DEMO["questions"]) == 12
    assert DEMO["budgets"] == [64, 128, 256, 512, 1024, 2048]
    assert set(DEMO["methods"]) == {"topk", "ppr_threshold", "knapsack", "pcst"}
    for n in DEMO["nodes"]:
        assert 0 <= n["x"] <= 1 and 0 <= n["y"] <= 1
    for e in DEMO["edges"]:
        assert str(e["f"]) in DEMO["facts"]


def test_every_selection_fits_its_budget_and_references_known_facts() -> None:
    for q in DEMO["questions"]:
        for g in q["gold"]:
            assert str(g) in DEMO["facts"]
        for method in DEMO["methods"]:
            for budget in DEMO["budgets"]:
                sel = q["selections"][method][str(budget)]
                assert sel["tokens"] <= budget
                assert all(str(f) in DEMO["facts"] for f in sel["facts"])
                assert sum(DEMO["facts"][str(f)]["tokens"] for f in sel["facts"]) <= budget


def test_showcase_covers_the_question_kinds() -> None:
    kinds = {q["kind"] for q in DEMO["questions"]}
    assert {"2hop", "3hop", "comparison", "temporal"} <= kinds
