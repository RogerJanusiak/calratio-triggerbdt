from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from calratiotriggerbdt.pages.combine import combine_reports

app = typer.Typer()
console = Console()


@app.command()
def pages(
    fetch_report: Path = typer.Option(
        Path("pages/fetch_report.html"), "--fetch-report",
        help="rjbdt fetch's report - skipped if it doesn't exist",
    ),
    train_report: Path = typer.Option(
        Path("pages/train_report.html"), "--train-report",
        help="rjbdt train's report - skipped if it doesn't exist",
    ),
    test_report: Optional[Path] = typer.Option(
        None, "--test-report", "--results-report",
        help="Report produced by rjbdt test - skipped if it doesn't exist",
    ),
    output: Path = typer.Option(
        Path("pages/site/index.html"), "--output", "-o",
        help="Where to write the combined HTML file (defaults to pages/site/index.html, matching GitHub Pages)",
    ),
) -> None:
    """Combine the fetch, train and test reports into one HTML file."""
    if test_report is None:
        test_report = Path("pages/test_report.html")
        if not test_report.exists():
            test_report = Path("pages/results_report.html")
    written = combine_reports(fetch_report, train_report, test_report, output)

    if not written:
        console.print("[yellow]No reports found - nothing written[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[green]✓[/green] Wrote {', '.join(written)} to {output.resolve()}")
    missing = {"fetch", "train", "results"} - set(written)
    if missing:
        console.print(f"[dim]Skipped (not found): {', '.join(sorted(missing))}[/dim]")


if __name__ == "__main__":
    app()
