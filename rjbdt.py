"""
Unified CLI entry point for this repo's tools.

    rjbdt train ...        - train the veto BDT (see train/train.py)
    rjbdt fetch ...         - fetch BDT training parquet, then write a check
                              report by default (see fetch/fetch.py, fetch/check.py)
    rjbdt fetch clear ...   - delete fetch's output files (see fetch/clear.py)
    rjbdt results ...       - score the veto BDT and current trigger emulation
                              on held-out data and write a report (see
                              results/results.py)
"""

from pathlib import Path
from typing import Optional

import typer

from fetch.clear import clear as run_clear
from fetch.fetch import DEFAULT_CONFIG_FILE, MIN_BACKGROUND_JZ, fetch as run_fetch
from results.results import results as run_results
from train.train import train as run_train

app = typer.Typer()
app.command("train")(run_train)
app.command("results")(run_results)

fetch_app = typer.Typer()
fetch_app.command("clear")(run_clear)


@fetch_app.callback(invoke_without_command=True)
def fetch_callback(
    ctx: typer.Context,
    config_file: Path = typer.Option(
        DEFAULT_CONFIG_FILE,
        "--config",
        "-c",
        exists=True,
        help="YAML config listing the signal/background datasets "
        "(defaults to core/samples.yaml)",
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
    # A Click/Typer group callback always runs before its subcommand (e.g.
    # `clear`) - invoke_without_command=True only makes a subcommand
    # optional, it doesn't skip this callback when one IS given. So this
    # guard is required: without it, `rjbdt fetch clear ...` would run a
    # full fetch before clear ever ran.
    if ctx.invoked_subcommand is not None:
        return
    run_fetch(
        config_file=config_file,
        output_dir=output_dir,
        max_events=max_events,
        num_files=num_files,
        only=only,
        all_jz=all_jz,
        report_path=report_path,
        report=report,
        verbosity=verbosity,
    )


app.add_typer(fetch_app, name="fetch")


if __name__ == "__main__":
    app()
