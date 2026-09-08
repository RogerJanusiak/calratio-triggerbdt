"""
Check for CalRatio BDT training data.

Scans the parquet files a `fetch` run produced in a directory, summarizes
each dataset (event/jet counts, signal/background split, GEV/CalRatio pass
counts, and sanity-check warnings), and writes a single self-contained HTML
report with signal/background histograms - one section per dataset, plus
one aggregate section across every dataset found.

Usage:
    fetch-check /path/to/output_dir
    fetch-check /path/to/output_dir --report my_report.html
"""

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import awkward as ak
import numpy as np
import typer
from rich.console import Console

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import

app = typer.Typer()
console = Console()

CHUNK_RE = re.compile(r"^(.*)_\d{3}\.parquet$")

HISTOGRAM_FIELDS = [
    "jet_pt",
    "jet_eta",
    "jet_phi",
    "jet_timing",
    "jet_width",
    "jet_emf",
    "mu",
    "n_nearby_tracks",
]


def discover_dataset_stems(output_dir: Path) -> list[str]:
    """Every dataset's file stem, one per group of _NNN.parquet chunks found."""
    stems = set()
    for p in output_dir.glob("*.parquet"):
        m = CHUNK_RE.match(p.name)
        if m:
            stems.add(m.group(1))
    return sorted(stems)


def load_dataset(output_dir: Path, stem: str) -> tuple[ak.Array, dict]:
    """Concatenate every chunk for one dataset, plus its _n_events.json sidecar."""
    chunk_files = sorted(output_dir.glob(f"{stem}_[0-9][0-9][0-9].parquet"))
    rows = ak.concatenate([ak.from_parquet(f) for f in chunk_files]) if chunk_files else ak.Array([])

    meta_path = output_dir / f"{stem}_n_events.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return rows, meta


@dataclass
class DatasetSummary:
    """Everything the report needs to know about one dataset's output."""

    label: str
    n_events: int
    n_jets: int
    n_signal_jets: int
    n_background_jets: int
    n_passes_gev: int
    n_passes_calratio: int
    n_passes_both: int
    sum_weight_train: float
    sum_weight_val: float
    sum_weight_total: float
    warnings: list[str] = field(default_factory=list)


def summarize_dataset(label: str, rows: ak.Array, meta: dict) -> DatasetSummary:
    """Compute the report's per-dataset stats and sanity-check warnings."""
    n_jets = len(rows)
    warnings: list[str] = []

    if n_jets == 0:
        warnings.append("No jets written")
        n_signal_jets = n_background_jets = 0
        n_passes_gev = n_passes_calratio = n_passes_both = 0
    else:
        signal_mask = ak.to_numpy(rows["signal"]).astype(bool)
        gev_mask = ak.to_numpy(rows["passes_gev"])
        calratio_mask = ak.to_numpy(rows["passes_calratio"])

        n_signal_jets = int(signal_mask.sum())
        n_background_jets = n_jets - n_signal_jets
        n_passes_gev = int(gev_mask.sum())
        n_passes_calratio = int(calratio_mask.sum())
        n_passes_both = int((gev_mask & calratio_mask).sum())

        for numeric_field in ("jet_pt", "jet_emf"):
            if np.isnan(ak.to_numpy(rows[numeric_field])).any():
                warnings.append(f"NaN values found in {numeric_field}")

    meta_n_jets = meta.get("n_jets")
    if meta_n_jets is not None and meta_n_jets != n_jets:
        warnings.append(
            f"Row count ({n_jets:,}) doesn't match sidecar n_jets ({meta_n_jets:,})"
        )

    return DatasetSummary(
        label=label,
        n_events=meta.get("n_events", 0),
        n_jets=n_jets,
        n_signal_jets=n_signal_jets,
        n_background_jets=n_background_jets,
        n_passes_gev=n_passes_gev,
        n_passes_calratio=n_passes_calratio,
        n_passes_both=n_passes_both,
        sum_weight_train=meta.get("sum_weight_train", 0.0),
        sum_weight_val=meta.get("sum_weight_val", 0.0),
        sum_weight_total=meta.get("sum_weight_total", 0.0),
        warnings=warnings,
    )


def derive_histogram_arrays(rows: ak.Array) -> dict[str, np.ndarray]:
    """Flat numpy array per histogram field, including the derived n_nearby_tracks."""
    if len(rows) == 0:
        return {}

    arrays = {}
    for field_name in HISTOGRAM_FIELDS:
        if field_name == "n_nearby_tracks":
            arrays[field_name] = ak.to_numpy(ak.num(rows["track_pt"], axis=1))
        else:
            arrays[field_name] = ak.to_numpy(rows[field_name])
    return arrays


def render_histogram(field_name: str, values: np.ndarray, is_signal: np.ndarray) -> str:
    """One signal-vs-background histogram, returned as a base64-encoded PNG."""
    fig, ax = plt.subplots(figsize=(5, 3.2))
    with np.errstate(invalid="ignore"):  # an all-signal/all-background side is an empty histogram
        ax.hist(values[~is_signal], bins=40, density=True, alpha=0.6, label="background", color="#4C72B0")
        ax.hist(values[is_signal], bins=40, density=True, alpha=0.6, label="signal", color="#DD8452")
    ax.set_xlabel(field_name)
    ax.set_ylabel("normalized")
    ax.legend(fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def render_dataset_histograms(rows: ak.Array) -> dict[str, str]:
    """One base64 PNG per histogram field for this dataset's rows."""
    if len(rows) == 0:
        return {}
    arrays = derive_histogram_arrays(rows)
    is_signal = ak.to_numpy(rows["signal"]).astype(bool)
    return {name: render_histogram(name, values, is_signal) for name, values in arrays.items()}


def _summary_table_html(summary: DatasetSummary) -> str:
    rows_html = "".join(
        f"<tr><td>{key}</td><td>{value}</td></tr>"
        for key, value in [
            ("Events", f"{summary.n_events:,}"),
            ("Jets", f"{summary.n_jets:,}"),
            ("Signal-labeled jets", f"{summary.n_signal_jets:,}"),
            ("Background-labeled jets", f"{summary.n_background_jets:,}"),
            ("Passes GEV", f"{summary.n_passes_gev:,}"),
            ("Passes CalRatio", f"{summary.n_passes_calratio:,}"),
            ("Passes both", f"{summary.n_passes_both:,}"),
            (
                "Sum weight (train / val / total)",
                f"{summary.sum_weight_train:.4g} / "
                f"{summary.sum_weight_val:.4g} / {summary.sum_weight_total:.4g}",
            ),
        ]
    )
    warnings_html = ""
    if summary.warnings:
        items = "".join(f"<li>{w}</li>" for w in summary.warnings)
        warnings_html = f"<ul class='warnings'>{items}</ul>"
    return f"<table>{rows_html}</table>{warnings_html}"


def _histograms_html(histograms: dict[str, str]) -> str:
    if not histograms:
        return "<p><em>No jets to plot.</em></p>"
    figures = "".join(
        f"<figure><img src='data:image/png;base64,{png}' /></figure>"
        for png in histograms.values()
    )
    return f"<div class='hist-grid'>{figures}</div>"


def render_report(
    aggregate_summary: DatasetSummary,
    aggregate_histograms: dict[str, str],
    dataset_summaries: list[DatasetSummary],
    dataset_histograms: list[dict[str, str]],
    output_dir: Path,
) -> str:
    """Build the full self-contained HTML report."""
    sections = []
    for summary, histograms in zip(dataset_summaries, dataset_histograms):
        warn_class = " class='has-warnings'" if summary.warnings else ""
        sections.append(
            f"<section{warn_class}><h2>{summary.label}</h2>"
            f"{_summary_table_html(summary)}{_histograms_html(histograms)}</section>"
        )

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Fetch check report</title>
<style>
body {{ font-family: -apple-system, sans-serif; margin: 2rem; background: #fafafa; color: #222; }}
h1 {{ margin-bottom: 0.2rem; }}
.subtitle {{ color: #666; margin-top: 0; }}
section {{ background: white; border: 1px solid #ddd; border-radius: 8px;
           padding: 1rem 1.5rem; margin-bottom: 1.5rem; }}
section.has-warnings {{ border-color: #e0a800; background: #fffbea; }}
table {{ border-collapse: collapse; margin-bottom: 0.75rem; }}
td {{ padding: 2px 10px 2px 0; }}
td:first-child {{ color: #555; }}
ul.warnings {{ color: #8a6d00; }}
.hist-grid {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
figure {{ margin: 0; }}
figure img {{ max-width: 320px; display: block; }}
</style>
</head>
<body>
<h1>Fetch check report</h1>
<p class="subtitle">{output_dir}</p>
<section><h2>All datasets ({len(dataset_summaries)})</h2>
{_summary_table_html(aggregate_summary)}
{_histograms_html(aggregate_histograms)}
</section>
{''.join(sections)}
</body>
</html>"""


@app.command()
def check(
    output_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Directory containing fetch's output parquet files"
    ),
    report: Path = typer.Option(
        Path("fetch_check_report.html"),
        "--report",
        "-r",
        help="Where to write the HTML report",
    ),
):
    """Validate fetch's output parquet files and write an HTML report."""
    console.print()
    console.print("Welcome to CalRatio BDT Fetch Check!", style="bold cyan", justify="center")
    console.print()

    stems = discover_dataset_stems(output_dir)
    if not stems:
        console.print(f"[yellow]No dataset parquet files found in {output_dir}[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"Found {len(stems)} datasets in {output_dir}")

    dataset_summaries: list[DatasetSummary] = []
    dataset_histograms: list[dict[str, str]] = []
    all_rows = []

    with console.status("Reading and summarizing datasets...", spinner="dots"):
        for stem in stems:
            rows, meta = load_dataset(output_dir, stem)
            label = meta.get("tag", stem)
            summary = summarize_dataset(label, rows, meta)
            dataset_summaries.append(summary)
            dataset_histograms.append(render_dataset_histograms(rows))
            if len(rows) > 0:
                all_rows.append(rows)

    aggregate_rows = ak.concatenate(all_rows) if all_rows else ak.Array([])
    aggregate_meta = {
        "n_events": sum(s.n_events for s in dataset_summaries),
        "n_jets": sum(s.n_jets for s in dataset_summaries),
        "sum_weight_train": sum(s.sum_weight_train for s in dataset_summaries),
        "sum_weight_val": sum(s.sum_weight_val for s in dataset_summaries),
        "sum_weight_total": sum(s.sum_weight_total for s in dataset_summaries),
    }
    aggregate_summary = summarize_dataset("All datasets", aggregate_rows, aggregate_meta)
    aggregate_histograms = render_dataset_histograms(aggregate_rows)

    n_warnings = sum(len(s.warnings) for s in dataset_summaries)
    if n_warnings:
        console.print(f"[yellow]⚠ {n_warnings} warning(s) found across {len(stems)} datasets[/yellow]")
    else:
        console.print("[green]✓[/green] No issues found")

    html = render_report(
        aggregate_summary, aggregate_histograms, dataset_summaries, dataset_histograms, output_dir
    )
    report.write_text(html)
    console.print(f"[green]✓[/green] Report written to {report.resolve()}")


if __name__ == "__main__":
    app()
