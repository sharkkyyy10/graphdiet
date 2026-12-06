import json
import subprocess
from pathlib import Path

from graphdiet import mbb

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_point_is_seeded_and_bracketed() -> None:
    a = mbb.bootstrap_point(128, [1, 0, 1, 1, 0, 1, 1, 1], seed=7)
    b = mbb.bootstrap_point(128, [1, 0, 1, 1, 0, 1, 1, 1], seed=7)
    assert a == b
    assert a["ci_low"] <= a["quality"] <= a["ci_high"]
    assert a["n"] == 8


def test_committed_result_matches_site_copy_and_validates() -> None:
    committed = ROOT / "results" / "mbb.json"
    assert committed.read_bytes() == (ROOT / "site" / "public" / "data" / "mbb.json").read_bytes()
    doc = json.loads(committed.read_text())
    assert doc["protocol"] == "graphdiet"
    proc = subprocess.run(
        ["node", "scripts/validate_mbb.mjs", str(committed), "--protocol", "graphdiet"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
