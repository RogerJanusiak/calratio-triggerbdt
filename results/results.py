"""
The `rjbdt results` CLI command - runs the same scan as
`results/pileup_bdt_background_study.ipynb` (current trigger emulation +
veto BDT ROC scan on held-out data) and writes a self-contained HTML report,
for automating what the notebook does interactively. The notebook stays as
the place to explore this analysis by hand; this command is for running it
without a Jupyter kernel (e.g. in CI, or from a script).

Usage:
    rjbdt results
    rjbdt results --num-files-multiplier 5 --report-path reports/run1.html
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from core.config import DEFAULT_CONFIG_FILE, DEFAULT_VETO_MODEL_PATH

app = typer.Typer()
console = Console()

SCORE_CUTS = np.concatenate([
    np.linspace(0.0, 0.9, 10),
    np.linspace(0.99, 1.0, 200),
])


def set_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level, format="%(message)s", datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False)], force=True,
    )


@app.command()
def results(
    config_file: Path = typer.Option(
        DEFAULT_CONFIG_FILE, "--config", "-c", exists=True,
        help="YAML config listing the signal/background datasets (defaults to core/samples.yaml)",
    ),
    veto_model: Path = typer.Option(
        DEFAULT_VETO_MODEL_PATH, "--model", "-m", exists=True,
        help="Trained veto BDT to score (defaults to rjbdt train's own default --output path)",
    ),
    num_files_multiplier: int = typer.Option(
        3, "--num-files-multiplier",
        help="Multiply fetch's own num_files/overrides by this, so there's enough volume "
        "past the training cutoff to fill the held-out test window. Ignored with --all-events, "
        "which fetches every file in each dataset regardless",
    ),
    all_events: bool = typer.Option(
        False, "--all-events",
        help="Full-scale run: fetch every file in each dataset and use every event from "
        "event_idx 10,000 onward (uncapped) instead of just the 10,000-19,999 test window - "
        "for the best statistics. Never touches the training events (event_idx < 10,000) either way",
    ),
    report_path: Path = typer.Option(
        Path("results_report.html"), "--report-path", "-r",
        help="Where to write the results report (self-contained HTML)",
    ),
    verbosity: int = typer.Option(0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"),
):
    """Score the veto BDT and the current trigger emulation on held-out data, and write a report."""
    set_logging(verbosity)

    console.print()
    console.print("Welcome to CalRatio BDT Results!", style="bold cyan", justify="center")
    console.print(
        "Scores the veto BDT and the current trigger emulation on held-out data "
        "and reports the event-level ROC comparison.",
        style="dim", justify="center",
    )
    console.print()

    from dataclasses import replace

    import results.veto_emulation as veto_emulation
    from core.config import load_config
    from results.report import build_report_figures, build_summary_rows, render_report
    from results.scan import run_scan

    veto_emulation.veto_model_path = veto_model
    veto_emulation._veto_bdt = None  # force a reload from the path just set, in case a prior run cached one

    console.rule("Load configuration", style="bold cyan")
    config = load_config(config_file)
    if all_events:
        # None = no cap, so ServiceX resolves every file in each dataset - the
        # full-scale run, no need to size num_files for a specific event window.
        config = replace(config, num_files=None, num_files_overrides={})
    else:
        config = replace(
            config,
            num_files=config.num_files * num_files_multiplier,
            num_files_overrides={d: n * num_files_multiplier for d, n in config.num_files_overrides.items()},
        )

    console.rule("Run scan (ServiceX)", style="bold cyan")
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("Scoring", total=len(config.datasets()))

        def on_dataset(name: str) -> None:
            progress.update(task, description=name)
            progress.advance(task)

        scan = run_scan(config, SCORE_CUTS, all_events=all_events, on_dataset=on_dataset)

    console.rule("Write report", style="bold cyan")
    figures = build_report_figures(scan, SCORE_CUTS)
    render_report(build_summary_rows(scan), figures, report_path)
    console.print(f"[green]✓[/green] Report written to {report_path.resolve()}")


if __name__ == "__main__":
    app()
