from pathlib import Path

import typer
from rich.console import Console

from calratiobdt.pages.combine import combine_reports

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
    results_report: Path = typer.Option(
        Path("pages/results_report.html"), "--results-report",
        help="Report produced by rjbdt test - skipped if it doesn't exist",
    ),
    output: Path = typer.Option(
        Path("pages/site/index.html"), "--output", "-o",
        help="Where to write the combined HTML file (defaults to pages/site/index.html, matching GitHub Pages)",
    ),
) -> None:
    """Combine the fetch/train/results reports into one HTML file."""
    written = combine_reports(fetch_report, train_report, results_report, output)

    if not written:
        console.print("[yellow]No reports found - nothing written[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[green]✓[/green] Wrote {', '.join(written)} to {output.resolve()}")
    missing = {"fetch", "train", "results"} - set(written)
    if missing:
        console.print(f"[dim]Skipped (not found): {', '.join(sorted(missing))}[/dim]")


if __name__ == "__main__":
    app()
