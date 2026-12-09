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
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from core.config import DEFAULT_CONFIG_FILE, DEFAULT_VETO_MODEL_PATH

app = typer.Typer()
console = Console()
STEP_STYLE = "bold cyan"

# The held-out AOD scan crosses the plotted 0–0.001 acceptance window
# between scores 0.70 and 0.80. Retain the earlier high-score coverage too.
SCORE_CUTS = np.concatenate([
    np.linspace(0.0, 0.7, 140, endpoint=False),
    np.linspace(0.7, 0.8, 200, endpoint=False),
    np.linspace(0.8, 0.9, 20, endpoint=False),
    np.linspace(0.9, 0.99, 40, endpoint=False),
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
    daod: bool = typer.Option(False, "--daod", help="Use DAOD offline containers."),
    input_format: Optional[str] = typer.Option(
        None,
        "--input-format",
        "-i",
        help="Input file format: 'daod' (offline containers) or "
        "'aod' (HLT containers, the default). Overrides input_format from the config",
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
    workers: Optional[int] = typer.Option(
        None, "--workers", "-j",
        help="Parallel worker processes for scoring files (defaults to one per CPU core)",
    ),
    checkpoint_dir: Path = typer.Option(
        Path("results_checkpoints"), "--checkpoint-dir",
        help="Where each file's result is written as it is scored. A rerun skips any file "
        "already recorded there, so an interrupted scan resumes instead of starting over. "
        "Delete the directory (or point this somewhere else) to rescore from scratch",
    ),
    resume: bool = typer.Option(
        True, "--resume/--no-resume",
        help="Reuse per-file results already in --checkpoint-dir. --no-resume rescores "
        "everything, still writing checkpoints as it goes",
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
    from core.config import load_config, normalize_input_format

    if not fetch_only:
        from results.scan import run_scan

        if not veto_model.exists():
            raise typer.BadParameter(f"Trained veto BDT not found: {veto_model}", param_hint="--model")

        # Checked here rather than left to fail inside a worker: every one of
        # the (many) per-file jobs would hit it independently, and the first
        # failure surfaces only after the pool has drained the rest.
        if not veto_emulation.track_model_path.exists():
            raise typer.BadParameter(
                f"Track-pileup model not found: {veto_emulation.track_model_path}\n"
                "It is expected alongside this checkout, at "
                "../calratioemulation/training/current_models/track_pileup_xgb.json",
                param_hint="track model",
            )

        veto_emulation.veto_model_path = veto_model
        veto_emulation._veto_bdt = None  # force a reload from the path just set, in case a prior run cached one

    console.rule("[1/5] Load configuration", style=STEP_STYLE)
    config = load_config(config_file)
    if config.input_format == "daod" and input_format is None and not daod:
        raise typer.BadParameter("This config selects DAOD. Pass --daod to use it.")
    if daod:
        if input_format is not None and input_format.lower() != "daod":
            raise typer.BadParameter("--daod conflicts with --input-format aod")
        input_format = "daod"
    if input_format is not None:
        config = replace(config, input_format=normalize_input_format(input_format))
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

    datasets = config.datasets()
    n_sig = sum(1 for _d, is_signal in datasets if is_signal)
    n_bkg = len(datasets) - n_sig
    window = (
        "every event from event_idx 10,000 onward (--all-events)" if all_events
        else "event_idx 10,000-19,999 (the held-out test window)"
    )
    workers_text = str(workers) if workers is not None else "auto (this pod's CPU quota)"
    veto_model_text = "(skipped - --fetch-only)" if fetch_only else veto_model.name
    checkpoint_text = f"{checkpoint_dir} ({'resume enabled' if resume else '--no-resume: rescoring everything'})"
    summary = (
        f"Input format: {config.input_format.upper()} (jets: {config.containers.jets})\n"
        f"[bold]{len(datasets)}[/bold] datasets "
        f"([cyan]{n_sig} signal[/cyan] / [magenta]{n_bkg} background[/magenta])\n"
        f"Veto model:     {veto_model_text}\n"
        f"Scoring window: {window}\n"
        f"Workers:        {workers_text}\n"
        f"Checkpoints:    {checkpoint_text}"
    )
    console.print(Panel(summary, title="Run configuration", border_style="cyan", expand=False))

    console.rule("[2/5] Fetch datasets (ServiceX)", style=STEP_STYLE)
    console.print(
        "Submitting every dataset to ServiceX. Datasets already delivered by an earlier "
        "run are served from the local cache and skip re-transforming - only datasets "
        "seen for the first time (or fetched with different settings) actually wait on "
        "a transform.",
        style="dim",
    )
    # Submit and download every dataset here, before any progress bar of our
    # own opens - deliver_all() renders its own Transform/Download bars,
    # which don't nest cleanly inside another live display.
    delivered = queries.deliver_all(queries.build_samples(config), config)
    console.print(f"[green]✓[/green] Delivered {len(delivered)} datasets")

    if fetch_only:
        return

    console.rule("[3/5] Load previous calculations", style=STEP_STYLE)
    if resume:
        console.print(
            f"Checking {checkpoint_dir} for results already scored by an earlier run of this "
            "exact configuration (same score cuts, veto model, and jet_pt binning) - any file "
            "found there is reused instead of rescored. Pass --no-resume to ignore it and "
            "rescore everything.",
            style="dim",
        )
    else:
        console.print(
            f"--no-resume: ignoring anything already in {checkpoint_dir} and rescoring every "
            "file (still writing checkpoints as it goes).",
            style="dim",
        )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        resume_task = progress.add_task("Checking datasets for previous results", total=len(config.datasets()))
        task = files_task = worker_task = None
        file_tasks: dict[str, int] = {}  # dataset name -> its own file-progress task, while in flight

        def on_resume_progress(datasets_checked: int, total_datasets: int) -> None:
            progress.update(resume_task, completed=datasets_checked, total=total_datasets)

        def on_plan(total_files: int, total_datasets: int, resumed: int) -> None:
            nonlocal task, files_task, worker_task
            progress.remove_task(resume_task)
            if resumed:
                progress.console.print(
                    f"[green]✓[/green] Resuming: {resumed} file(s) already scored, "
                    f"{total_files} left across {total_datasets} dataset(s)"
                )
            else:
                progress.console.print(
                    "[green]✓[/green] No previous calculations found - running all calculations"
                )
            progress.console.rule("[4/5] Calculate samples", style=STEP_STYLE)
            task = progress.add_task("Scoring datasets", total=total_datasets)
            # Files, not datasets, are the unit of work - so this is the bar
            # that actually moves steadily. The dataset bar above can sit
            # still for a long time when one dataset has many files.
            files_task = progress.add_task("Scoring files", total=total_files)
            worker_task = progress.add_task("Workers busy", total=1, completed=0)

        def on_dataset(name: str) -> None:
            file_task = file_tasks.pop(name, None)
            if file_task is not None:
                progress.remove_task(file_task)
            progress.advance(task)

        def on_file_progress(name: str, files_completed: int, total_files: int) -> None:
            progress.advance(files_task)
            file_task = file_tasks.get(name)
            if file_task is None:
                file_tasks[name] = progress.add_task(
                    f"  {name} (files)", total=total_files, completed=files_completed
                )
            else:
                progress.update(file_task, completed=files_completed)

        def on_worker_activity(active: int, total_workers: int) -> None:
            progress.update(worker_task, completed=active, total=total_workers)

        scan = run_scan(
            config, SCORE_CUTS, delivered, all_events=all_events,
            on_dataset=on_dataset, on_file_progress=on_file_progress,
            on_worker_activity=on_worker_activity, on_plan=on_plan,
            on_resume_progress=on_resume_progress,
            max_workers=workers, checkpoint_dir=checkpoint_dir, resume=resume,
        )

    console.rule("[5/5] Write report", style=STEP_STYLE)
    from results.report import build_report_figures, build_summary_rows, render_report

    figures = build_report_figures(scan, SCORE_CUTS)
    render_report(build_summary_rows(scan), figures, report_path)
    console.print(f"[green]✓[/green] Report written to {report_path.resolve()}")


if __name__ == "__main__":
    app()
