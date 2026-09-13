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
STEP_STYLE = "bold cyan"

SCORE_CUTS = np.concatenate([
    np.linspace(0.0, 0.9, 10),
    np.linspace(0.99, 1.0, 20),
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
        DEFAULT_VETO_MODEL_PATH, "--model", "-m",
        help="Trained veto BDT to score (defaults to rjbdt train's own default --output path). "
        "Not required with --fetch-only, since that never touches it",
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
    fetch_only: bool = typer.Option(
        False, "--fetch-only",
        help="Only submit to ServiceX and download the files, then stop - no scoring, no "
        "report. Useful for pre-warming the local ServiceX cache before a full run "
        "(combine with --all-events for the full-scale volume)",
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

    import results.queries as queries
    import results.veto_emulation as veto_emulation
    from core.config import load_config

    if not fetch_only:
        from results.scan import run_scan

        if not veto_model.exists():
            raise typer.BadParameter(f"Trained veto BDT not found: {veto_model}", param_hint="--model")

        veto_emulation.veto_model_path = veto_model
        veto_emulation._veto_bdt = None  # force a reload from the path just set, in case a prior run cached one

    console.rule("[1/4] Load configuration", style=STEP_STYLE)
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

    console.rule("[2/4] Fetch datasets (ServiceX)", style=STEP_STYLE)
    # deliver_all() submits and downloads every dataset before iter_data ever
    # yields the first one, so the very first on_dataset call below is exactly
    # the moment ServiceX is done and local scoring starts - that's where
    # step 3 begins.
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("Fetching" if fetch_only else "Scoring", total=len(config.datasets()))
        started_scoring = False

        def on_dataset(name: str) -> None:
            nonlocal started_scoring
            if not started_scoring and not fetch_only:
                console.rule("[3/4] Calculate samples", style=STEP_STYLE)
                started_scoring = True
            progress.update(task, description=name)
            progress.advance(task)

        if fetch_only:
            # Just drive the same fetch iter_data uses everywhere else - run_scan
            # is for scoring, and there's nothing to score here.
            for _ in queries.iter_data(config, all_events=all_events, on_dataset=on_dataset):
                pass
        else:
            scan = run_scan(config, SCORE_CUTS, all_events=all_events, on_dataset=on_dataset)

    if fetch_only:
        console.print(f"[green]✓[/green] Fetched {len(config.datasets())} datasets")
        return

    console.rule("[4/4] Write report", style=STEP_STYLE)
    from results.report import build_report_figures, build_summary_rows, render_report

    figures = build_report_figures(scan, SCORE_CUTS)
    render_report(build_summary_rows(scan), figures, report_path)
    console.print(f"[green]✓[/green] Report written to {report_path.resolve()}")


if __name__ == "__main__":
    app()
