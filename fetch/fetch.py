"""
Fetch for CalRatio BDT training data.

Reads a config listing signal and background datasets plus the selection,
submits datasets to ServiceX, and writes a parquet per dataset into
``output_dir``. Every run also writes a self-contained HTML check report
(see fetch/check.py's ``write_check_report``) once fetching is done -
``--no-report`` skips it, ``--report-path`` changes where it goes.

Usage:
    rjbdt fetch -v
    rjbdt fetch --config samples.yaml --max-events 2000 --num-files 1 -vv
    rjbdt fetch --no-report

If no config file is given, defaults to fetch/samples.yaml.
"""

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

app = typer.Typer()
console = Console()

DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "samples.yaml"

STEP_STYLE = "bold cyan"

MIN_BACKGROUND_JZ = 3


def run_plan(plan, n_total: int, config, model) -> tuple[int, int, int]:
    """
    Submit every planned dataset to ServiceX in one batch, then run the
    fetch pipeline over each. One dataset failing doesn't stop the rest.

    Returns (n_ok, n_fail, total_jets).
    """
    from .driver import run_fetch
    from .query import build_sample, deliver_all

    n_ok = n_fail = 0
    total_jets = 0

    console.rule("[4/6] Fetch datasets (ServiceX)", style=STEP_STYLE)
    if not plan:
        console.print("[green]✓[/green] Nothing to fetch")
        console.rule("[5/6] Process & write", style=STEP_STYLE)
        console.print("[green]✓[/green] Nothing to process")
        return n_ok, n_fail, total_jets

    samples = [build_sample(item.name, item.dataset, item.is_signal, config) for item in plan]

    console.print(f"Submitting {len(samples)} datasets to ServiceX...")
    results = deliver_all(samples, config)  # renders its own Transform/Download progress bars
    console.print(f"[green]✓[/green] Fetched {len(samples)} datasets")

    console.rule("[5/6] Process & write", style=STEP_STYLE)

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("Processing", total=len(plan))
        for item in plan:
            kind = "signal" if item.is_signal else "bkg"
            progress.update(task, description=f"{item.info.tag} ({kind})")

            try:
                n = run_fetch(
                    item.dataset,
                    results[item.name],
                    item.info,
                    config,
                    str(item.output),
                    model=model,
                )
                total_jets += n
                if n == 0:
                    progress.console.print(
                        f"  [yellow]⚠[/yellow] {item.info.tag}: no jets survived the selection"
                    )
                n_ok += 1
            except Exception as exc:  # noqa: BLE001 - one bad dataset shouldn't kill the run
                progress.console.print(f"  [bold red]✗[/bold red] {item.info.tag}: {exc}")
                n_fail += 1

            progress.advance(task)

    return n_ok, n_fail, total_jets


def set_logging(verbosity: int) -> None:
    level = (
        logging.WARNING
        if verbosity == 0
        else logging.INFO if verbosity == 1 else logging.DEBUG
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False)],
        force=True,
    )


@app.command()
def fetch(
    config_file: Path = typer.Option(
        DEFAULT_CONFIG_FILE,
        "--config",
        "-c",
        exists=True,
        help="YAML config listing the signal/background datasets "
        "(defaults to fetch/samples.yaml)",
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", "-d", help="Override output_dir from the config"
    ),
    max_events: Optional[int] = typer.Option(
        None, "--max-events", help="Override limits.max_events from the config"
    ),
    num_files: Optional[int] = typer.Option(
        None, "--num-files", "-f", help="Override limits.num_files from the config"
    ),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Only fetch datasets whose DID contains this substring (e.g. 'JZ4')",
    ),
    all_jz: bool = typer.Option(
        False,
        "--all-jz",
        help=f"Also fetch JZ0-JZ{MIN_BACKGROUND_JZ - 1} (skipped by default - "
        "see samples.yaml's background_xsec for why)",
    ),
    report_path: Path = typer.Option(
        Path("fetch_check_report.html"),
        "--report-path",
        "-r",
        help="Where to write the fetch check report (self-contained HTML)",
    ),
    report: bool = typer.Option(
        True,
        "--report/--no-report",
        help="Write the fetch check report after fetching (on by default)",
    ),
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    """Fetch BDT training parquet for every dataset in the YAML config."""
    set_logging(verbosity)

    console.print()
    console.print("Welcome to CalRatio BDT Fetch!", style="bold cyan", justify="center")
    console.print(
        "Fetches signal/background datasets from a YAML config, scores tracks "
        "with the track-pileup model, and writes a parquet per dataset.",
        style="dim",
        justify="center",
    )
    console.print()

    from .config import build_fetch_plan, jz_index, load_config, validate_output_dir
    from .query import load_track_model

    console.rule("[1/6] Load configuration", style=STEP_STYLE)

    config = load_config(config_file)

    if output_dir is not None:
        config.output_dir = output_dir
    if max_events is not None:
        config.max_events = max_events
    if num_files is not None:
        config.num_files = num_files

    validate_output_dir(config.output_dir)

    datasets = config.datasets()
    n_low_jz_skipped = 0
    if only:
        datasets = [(d, s) for d, s in datasets if only in d]
        if not datasets:
            raise ValueError(f"--only '{only}' matched no datasets in the config")
    elif not all_jz:
        kept = [
            (d, s) for d, s in datasets
            if s or (jz_index(d) or 0) >= MIN_BACKGROUND_JZ
        ]
        n_low_jz_skipped = len(datasets) - len(kept)
        datasets = kept

    if not config.track_model.exists():
        raise FileNotFoundError(f"Track-pileup model not found: {config.track_model}")

    n_sig = sum(1 for _, s in datasets if s)
    n_bkg = len(datasets) - n_sig
    summary = (
        f"[bold]{len(datasets)}[/bold] datasets "
        f"([cyan]{n_sig} signal[/cyan] / [magenta]{n_bkg} background[/magenta])\n"
        f"Output dir:   {config.output_dir}\n"
        f"Track model:  {config.track_model.name}\n"
        f"Limits:       num_files={config.num_files}, max_events={config.max_events}"
    )
    if n_low_jz_skipped:
        summary += (
            f"\n[dim]Skipped {n_low_jz_skipped} JZ0-JZ{MIN_BACKGROUND_JZ - 1} dataset(s) "
            "(pass --all-jz to include them)[/dim]"
        )
    console.print(Panel(summary, title="Run configuration", border_style="cyan", expand=False))

    console.rule("[2/6] Load track-pileup model", style=STEP_STYLE)
    with console.status("Loading model...", spinner="dots"):
        model = load_track_model(config.track_model)
    console.print("[green]✓[/green] Model loaded")

    console.rule("[3/6] Plan datasets", style=STEP_STYLE)
    plan, n_skip = build_fetch_plan(datasets, config)
    console.print(f"[green]✓[/green] {len(plan)} to fetch, {n_skip} already fetched (skipped)")

    n_ok, n_fail, total_jets = run_plan(plan, len(datasets), config, model)

    report_line = ""
    if report:
        console.rule("[6/6] Write report", style=STEP_STYLE)
        from .check import write_check_report

        outcome = write_check_report(
            config.output_dir, report_path, config.background_xsec, config.luminosity_fb
        )
        if outcome is None:
            console.print("[yellow]No dataset output found to report on[/yellow]")
        else:
            n_datasets, n_warnings = outcome
            if n_warnings:
                console.print(
                    f"[yellow]⚠ {n_warnings} warning(s) found across {n_datasets} datasets[/yellow]"
                )
            else:
                console.print("[green]✓[/green] No issues found")
            console.print(f"[green]✓[/green] Report written to {report_path.resolve()}")
            report_line = f"\nReport: {report_path.resolve()}"

    console.print()
    result_style = "green" if n_fail == 0 else "yellow"
    result = (
        f"[green]{n_ok} succeeded[/green]  ·  "
        f"[cyan]{n_skip} skipped[/cyan]  ·  "
        f"[red]{n_fail} failed[/red]  ·  out of {len(datasets)}\n"
        f"{total_jets:,} jets written to {config.output_dir}"
        f"{report_line}"
    )
    console.print(Panel(result, title="Done", border_style=result_style, expand=False))


if __name__ == "__main__":
    app()
