"""Command line interface: ``graphdiet world|build|ask|bench|demo``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from graphdiet import mbb

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Feed the model the subgraph, not the library."
)


@app.command()
def bench(
    out: Annotated[Path, typer.Option(help="Where to write the MBB result file.")] = Path("results/mbb.json"),
    quick: Annotated[bool, typer.Option("--quick", help="Small configuration for CI.")] = False,
    full: Annotated[bool, typer.Option("--full", help="Full configuration for committed results.")] = False,
) -> None:
    """Run the benchmark and write an MBB result file."""
    if quick == full:
        raise typer.BadParameter("pass exactly one of --quick or --full")
    flag = "--quick" if quick else "--full"
    # Bootstrap fixture (phase P0): a hand-made six-fact case, replaced by the real benchmark in P4.
    gold = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    runs = []
    for method, take in (("bootstrap:all", 6), ("baseline:first_half", 3)):
        points = [
            mbb.bootstrap_point(b, [gold[i] for i in range(min(take, b // 32))] or [0.0], 1)
            for b in (64, 128, 256)
        ]
        runs.append({"method": method, "points": points})
    doc = mbb.document(
        task="bootstrap_fixture",
        quality_metric="fixture_support",
        runs=runs,
        seed=1,
        command=f"graphdiet bench {flag} --out {out.as_posix()}",
    )
    mbb.write(doc, out)
    typer.echo(f"wrote {out}")


@app.command()
def version() -> None:
    """Print the package version."""
    from graphdiet import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
