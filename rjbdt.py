"""
Unified CLI entry point for this repo's tools.

    rjbdt train ...        - train the veto BDT (see train/train.py)
    rjbdt fetch ...         - fetch BDT training parquet, then write a fetch
                              report by default (see fetch/fetch.py, fetch/check.py)
    rjbdt fetch clear ...   - delete fetch's output files (see fetch/clear.py)
    rjbdt results ...       - score the veto BDT and current trigger emulation
                              on held-out data and write a report (see
                              results/results.py)
    rjbdt pages ...         - combine the fetch/train/results reports into
                              one small static site (see pages/pages.py)
"""

from pathlib import Path
from typing import Optional

import typer

from fetch.clear import clear as run_clear
from fetch.fetch import DEFAULT_CONFIG_FILE, fetch as run_fetch
from pages.pages import pages as run_pages
from results.results import results as run_results
from train.train import train as run_train

app = typer.Typer()
app.command("train")(run_train)
app.command("results")(run_results)
app.command("pages")(run_pages)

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
    daod: bool = typer.Option(False, "--daod", help="Use DAOD offline containers."),
    input_format: Optional[str] = typer.Option(
        None,
        "--input-format",
        "-i",
        help="Input file format: 'daod' (offline containers) or "
        "'aod' (HLT containers, the default). Overrides input_format from the config",
    ),
    only: Optional[str] = typer.Option(
        None,
        "--only",
        help="Only fetch datasets whose DID contains this substring (e.g. 'JZ4')",
    ),
    report_path: Path = typer.Option(
        Path("fetch_report.html"),
        "--report-path",
        "-r",
        help="Where to write the fetch report (self-contained HTML)",
    ),
    report: bool = typer.Option(
        True,
        "--report/--no-report",
        help="Write the fetch report after fetching (on by default)",
    ),
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    """Fetch BDT training parquet for every dataset in the YAML config."""
    if ctx.invoked_subcommand is not None:
        return
    run_fetch(
        config_file=config_file,
        output_dir=output_dir,
        input_format=input_format,
        daod=daod,
        max_events=max_events,
        num_files=num_files,
        only=only,
        report_path=report_path,
        report=report,
        verbosity=verbosity,
    )


app.add_typer(fetch_app, name="fetch")


if __name__ == "__main__":
    app()
