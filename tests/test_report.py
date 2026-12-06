import json
from pathlib import Path

from graphdiet.report import END, START, results_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_readme_results_come_from_the_committed_result_file() -> None:
    readme = (ROOT / "README.md").read_text()
    block = readme.split(START, 1)[1].split(END, 1)[0].strip()
    doc = json.loads((ROOT / "results" / "mbb.json").read_text())
    assert block == results_markdown(doc).strip()
