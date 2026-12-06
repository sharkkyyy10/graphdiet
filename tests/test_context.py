import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from graphdiet.context import make_context
from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Scorer
from graphdiet.select import METHODS
from graphdiet.serialize import tokens
from graphdiet.world import World, WorldConfig, generate

WORLD: World = generate(WorldConfig.quick(seed=11))
KG = KnowledgeGraph.oracle(WORLD)
SCORER = Scorer(KG)


@settings(max_examples=60, deadline=None)
@given(
    st.sampled_from(WORLD.questions),
    st.sampled_from(METHODS),
    st.integers(min_value=16, max_value=2048),
)
def test_rendered_context_never_exceeds_budget(q: object, method: str, budget: int) -> None:
    ctx = make_context(SCORER, KG, q.text, method, budget)  # type: ignore[attr-defined]
    assert tokens(ctx.yaml) == ctx.tokens <= budget
    if ctx.yaml:
        assert isinstance(yaml.safe_load(ctx.yaml), dict)


def test_cli_world_build_ask(tmp_path: Path) -> None:
    exe = str(Path(sys.executable).with_name("graphdiet"))
    run = lambda *a: subprocess.run([exe, *a], check=True, capture_output=True, text=True)  # noqa: E731
    run("world", "--quick", "--seed", "4", "--out", str(tmp_path / "world"))
    out = run("build", str(tmp_path / "world" / "docs"), "--out", str(tmp_path / "graph.pkl"))
    assert "extraction vs ground truth" in out.stdout
    w = World.load(tmp_path / "world")
    q = next(q for q in w.questions if q.kind == "2hop")
    res = run("ask", str(tmp_path / "graph.pkl"), q.text, "--budget", "128", "--method", "pcst")
    assert "src:" in res.stdout and "/128 tokens" in res.stderr


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_context(SCORER, KG, "Who founded Acme Labs?", "magic", 64)
