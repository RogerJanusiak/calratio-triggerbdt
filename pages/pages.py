"""
`rjbdt pages` - combines the three reports rjbdt's other commands already
write (`rjbdt fetch`'s fetch report, `rjbdt train`'s training report, and
`rjbdt results`' results report) into one combined HTML file (defaults to
`public/index.html`, matching GitLab Pages' convention), with a short
"what this page shows" description on every section.

This command only writes a file - it doesn't touch git. Commit the output
yourself (e.g. `git add public/index.html && git commit`) to publish it via
the repo's `pages` CI job (see .gitlab-ci.yml).

Usage:
    rjbdt pages
    rjbdt pages --fetch-report fetch_report.html --train-report train_report.html \\
        --results-report results_report.html --output public/index.html
"""

from pathlib import Path

import typer
from rich.console import Console

from pages.combine import combine_reports

app = typer.Typer()
console = Console()


@app.command()
def pages(
    fetch_report: Path = typer.Option(
        Path("fetch_report.html"), "--fetch-report",
        help="rjbdt fetch's report - skipped if it doesn't exist",
    ),
    train_report: Path = typer.Option(
        Path("train_report.html"), "--train-report",
        help="rjbdt train's report - skipped if it doesn't exist",
    ),
    results_report: Path = typer.Option(
        Path("results_report.html"), "--results-report",
        help="rjbdt results' report - skipped if it doesn't exist",
    ),
    output: Path = typer.Option(
        Path("public/index.html"), "--output", "-o",
        help="Where to write the combined HTML file (defaults to public/index.html, matching GitLab Pages)",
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
