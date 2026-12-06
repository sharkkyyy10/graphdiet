"""Command line interface: ``graphdiet world|build|ask|bench|demo``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from graphdiet import mbb
from graphdiet.extract import evaluate, extract, read_docs
from graphdiet.graph import KnowledgeGraph
from graphdiet.world import World, WorldConfig, fact_counts, generate, question_counts

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Feed the model the subgraph, not the library."
)


@app.command()
def world(
    out: Annotated[Path, typer.Option(help="Output folder for docs/ and world.json.")] = Path("data/world"),
    seed: Annotated[int, typer.Option(help="World seed.")] = 1,
    quick: Annotated[bool, typer.Option("--quick", help="Quarter-size world for CI.")] = False,
) -> None:
    """Generate the synthetic evaluation world (documents plus exact ground truth)."""
    cfg = WorldConfig.quick(seed) if quick else WorldConfig(seed=seed)
    w = generate(cfg)
    w.save(out)
    typer.echo(f"{len(w.entities)} entities, {len(w.facts)} facts, {len(w.docs)} docs -> {out}")
    typer.echo(f"relations: {fact_counts(w)}")
    typer.echo(f"questions: {question_counts(w)}")


@app.command()
def build(
    docs: Annotated[Path, typer.Argument(help="Folder of .txt documents.")],
    out: Annotated[Path, typer.Option(help="Where to write the graph.")] = Path("data/graph.pkl"),
) -> None:
    """Extract triples from documents and build the knowledge graph."""
    from graphdiet.extract import build_alias_table

    parsed = read_docs(docs)
    triples = extract(parsed)
    kg = KnowledgeGraph.from_triples(triples, build_alias_table(parsed))
    kg.save(out)
    typer.echo(f"{len(parsed)} docs -> {kg.stats()} -> {out}")
    truth = docs.parent / "world.json"
    if truth.exists():
        w = World.load(truth)
        score = evaluate(((sid, f.key, f.date) for f in w.facts for sid in f.src), triples)
        typer.echo(f"extraction vs ground truth: {score.as_dict()}")


@app.command()
def bench(
    out: Annotated[Path, typer.Option(help="Where to write the MBB result file.")] = Path("results/mbb.json"),
    quick: Annotated[
        bool, typer.Option("--quick", help="Quarter-size world for CI (under 2 minutes).")
    ] = False,
    full: Annotated[bool, typer.Option("--full", help="Full world; produces the committed results.")] = False,
    seed: Annotated[int, typer.Option(help="World seed (results are reported on seed 1).")] = 1,
) -> None:
    """Run the benchmark and write an MBB result file."""
    from graphdiet import bench as bench_mod

    if quick == full:
        raise typer.BadParameter("pass exactly one of --quick or --full")
    flag = "--quick" if quick else "--full"
    cfg = WorldConfig.quick(seed) if quick else WorldConfig(seed=seed)
    seed_arg = "" if seed == 1 else f" --seed {seed}"
    command = f"graphdiet bench {flag}{seed_arg} --out {out.as_posix()}"
    doc = bench_mod.run(cfg, command, progress=lambda m: typer.echo(m, err=True))
    mbb.write(doc, out)
    typer.echo(f"wrote {out}")


@app.command()
def ask(
    graph: Annotated[Path, typer.Argument(help="Graph built by `graphdiet build`.")],
    question: Annotated[str, typer.Argument(help="The question.")],
    budget: Annotated[int, typer.Option(help="Token budget for the context.")] = 256,
    method: Annotated[str, typer.Option(help="topk, ppr_threshold, knapsack or pcst.")] = "knapsack",
    disputes: Annotated[
        bool | None,
        typer.Option("--disputes/--no-disputes", help="Show the disputed block (default: MOONSHOT)."),
    ] = None,
) -> None:
    """Print the evidence subgraph for a question as compact YAML."""
    from graphdiet.context import make_context
    from graphdiet.score import Scorer

    kg = KnowledgeGraph.load(graph)
    ctx = make_context(Scorer(kg), kg, question, method, budget, disputes=disputes)
    typer.echo(ctx.yaml, nl=False)
    typer.echo(f"# {ctx.tokens}/{budget} tokens, {len(ctx.facts)} facts, method {method}", err=True)


@app.command()
def demo(
    out: Annotated[Path, typer.Option(help="Where to write the figure data.")] = Path(
        "site/public/data/demo-graph.json"
    ),
    seed: Annotated[int, typer.Option(help="World seed.")] = 1,
) -> None:
    """Write the site's figure data: a laid-out subgraph and 12 showcase questions."""
    from graphdiet import demo as demo_mod

    data = demo_mod.write(WorldConfig(seed=seed), out)
    typer.echo(
        f"{len(data['nodes'])} nodes, {len(data['edges'])} edges, {len(data['questions'])} questions -> {out}"
    )


@app.command()
def report(
    readme: Annotated[Path, typer.Option(help="README to update.")] = Path("README.md"),
    results: Annotated[Path, typer.Option(help="MBB result file.")] = Path("results/mbb.json"),
) -> None:
    """Rewrite the README's results block from the committed result file."""
    from graphdiet.report import update_readme

    changed = update_readme(readme, results)
    typer.echo(f"{readme}: {'updated' if changed else 'already up to date'}")


@app.command()
def version() -> None:
    """Print the package version."""
    from graphdiet import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
