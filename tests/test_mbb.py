import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from graphdiet import mbb

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [64, 128, 256, 512, 1024, 2048]


def validate(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", "scripts/validate_mbb.mjs", str(path), "--protocol", "graphdiet"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def check_schema(doc: dict) -> None:  # type: ignore[type-arg]
    assert doc["mbb_version"] == 1 and doc["protocol"] == "graphdiet"
    assert doc["budget_unit"] == "tokens"
    names = [r["method"] for r in doc["runs"]]
    assert "graphdiet:knapsack" in names and any(n.startswith("baseline:") for n in names)
    for r in doc["runs"]:
        assert [p["budget"] for p in r["points"]] == BUDGETS
        for p in r["points"]:
            assert 0 <= p["ci_low"] <= p["quality"] <= p["ci_high"] <= 1
            assert 0 <= p["exact_support"] <= p["quality"] + 1e-9
    tasks = {t["task"] for t in doc.get("tasks", [])}
    assert {"unanswerable_abstention_support", "dispute_coverage"} <= tasks
    for task in doc.get("tasks", []):
        for k in ("task", "quality_metric", "budget_unit", "runs"):
            assert k in task
        for r in task["runs"]:
            budgets = [p["budget"] for p in r["points"]]
            assert budgets == sorted(set(budgets))
            for p in r["points"]:
                assert p["ci_low"] <= p["quality"] <= p["ci_high"]


def test_bootstrap_point_is_seeded_and_bracketed() -> None:
    a = mbb.bootstrap_point(128, [1, 0, 1, 1, 0, 1, 1, 1], seed=7)
    assert a == mbb.bootstrap_point(128, [1, 0, 1, 1, 0, 1, 1, 1], seed=7)
    assert a["ci_low"] <= a["quality"] <= a["ci_high"]
    assert a["n"] == 8
    with pytest.raises(ValueError):
        mbb.bootstrap_point(64, [], seed=1)


def test_committed_result_matches_site_copy_and_validates() -> None:
    committed = ROOT / "results" / "mbb.json"
    assert committed.read_bytes() == (ROOT / "site" / "public" / "data" / "mbb.json").read_bytes()
    doc = json.loads(committed.read_text())
    check_schema(doc)
    assert doc["generated_by"] == "graphdiet bench --full --out results/mbb.json"
    proc = validate(committed)
    assert proc.returncode == 0, proc.stderr


def test_quick_bench_is_fast_and_valid(tmp_path: Path) -> None:
    out = tmp_path / "mbb.json"
    t0 = time.time()
    exe = Path(sys.executable).with_name("graphdiet")
    subprocess.run([str(exe), "bench", "--quick", "--out", str(out)], check=True, capture_output=True)
    assert time.time() - t0 < 120
    check_schema(json.loads(out.read_text()))
    assert validate(out).returncode == 0
