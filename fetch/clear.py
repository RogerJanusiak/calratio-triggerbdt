"""
Clear fetch's output.

Deletes a `rjbdt fetch` run's output files (chunked parquet + their
_n_events.json sidecars) from a directory - anything else in the directory
(like a check report) is left alone.

Usage:
    rjbdt fetch clear
    rjbdt fetch clear /path/to/output_dir --yes
"""

from pathlib import Path

import typer
from rich.console import Console

from .check import CHUNK_RE
from core.config import DEFAULT_OUTPUT_DIR

app = typer.Typer()
console = Console()


def discover_output_files(output_dir: Path) -> list[Path]:
    """Every file fetch itself writes into output_dir: chunked parquet (matching
    CHUNK_RE, same as check.discover_dataset_stems) plus their _n_events.json
    sidecars - not the report or anything else that might be in the directory."""
    chunks = [p for p in output_dir.glob("*.parquet") if CHUNK_RE.match(p.name)]
    sidecars = list(output_dir.glob("*_n_events.json"))
    return sorted(chunks + sidecars)


@app.command()
def clear(
    output_dir: Path = typer.Argument(
        DEFAULT_OUTPUT_DIR,
        file_okay=False,
        help="Directory to clear fetch's output from (defaults to the fetch "
        "default output dir)",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt"
    ),
):
    """Delete fetch's output (chunked parquet + _n_events.json sidecars) from a directory."""
    # soft_wrap=True on every print here: these are single-line status
    # messages that interpolate a path of arbitrary length - without it,
    # rich wraps to the console's detected width and can break a line
    # mid-word (e.g. "does not exist" -> "does\nnot exist"), which is both
    # ugly and broke a test that only passed under a wide local terminal.
    if not output_dir.exists():
        console.print(f"[yellow]{output_dir} does not exist - nothing to clear[/yellow]", soft_wrap=True)
        return

    files = discover_output_files(output_dir)
    if not files:
        console.print(f"[yellow]No fetch output found in {output_dir} - nothing to clear[/yellow]", soft_wrap=True)
        return

    console.print(f"Found {len(files)} file(s) in {output_dir}:", soft_wrap=True)
    for f in files:
        console.print(f"  {f.name}", soft_wrap=True)

    if not yes and not typer.confirm(f"Delete these {len(files)} file(s)?"):
        console.print("[yellow]Aborted - nothing deleted[/yellow]")
        raise typer.Exit(code=1)

    for f in files:
        f.unlink()

    console.print(f"[green]✓[/green] Deleted {len(files)} file(s) from {output_dir}", soft_wrap=True)


if __name__ == "__main__":
    app()
