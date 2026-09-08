"""
Check for CalRatio BDT training data.

Scans the parquet files a `fetch` run produced in a directory, summarizes
each dataset (event/jet counts, signal/background split, GEV/CalRatio pass
counts, and sanity-check warnings), and writes a single PDF report with
signal/background histograms - one page per dataset, plus one aggregate
section across every dataset found.

Usage:
    fetch-check /path/to/output_dir
    fetch-check /path/to/output_dir --report my_report.pdf
"""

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
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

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
    is_signal: bool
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
        is_signal=bool(meta.get("is_signal", False)),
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


def build_histogram_figure(
    field_name: str, series: list[tuple[str, np.ndarray, np.ndarray, str]]
) -> Figure:
    """One field's mcEventWeight-weighted, density-normalized histogram, with
    one or more overlaid series as (label, values, weights, color).
    """
    fig, ax = plt.subplots(figsize=(5, 3.2))
    with np.errstate(invalid="ignore"):  # an empty series draws nothing
        for label, values, weights, color in series:
            if len(values) == 0:
                continue
            ax.hist(values, bins=40, weights=weights, density=True, alpha=0.6, label=label, color=color)
    ax.set_xlabel(field_name)
    ax.set_ylabel("weighted density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def per_dsid_normalized_weight(rows: ak.Array) -> np.ndarray:
    """mcEventWeight normalized per dsid to sum to 1.

    The convention already established for pooling signal benchmark points
    (training/veto_training/training.py, README.md#weighting): the ~44
    signal points' absolute mcEventWeight scales differ from each other by
    up to ~19 orders of magnitude, so pooling raw mcEventWeight across
    multiple dsids would let one benchmark point dominate. Normalizing each
    dsid's weight to its own sum first keeps every point's real internal
    event structure while giving every point equal total say once combined.
    Only matters when pooling multiple dsids together - a single dataset's
    own histogram is unaffected by this vs. raw mcEventWeight, since
    dividing every weight by the same constant doesn't change a
    density-normalized histogram's shape.
    """
    dsid = ak.to_numpy(rows["dsid"])
    weight = ak.to_numpy(rows["mcEventWeight"])
    out = np.zeros_like(weight, dtype=float)
    for one_dsid in np.unique(dsid):
        mask = dsid == one_dsid
        total = weight[mask].sum()
        out[mask] = weight[mask] / total if total != 0 else 0.0
    return out


LINEAR_X_MAX_PT = 200.0  # linear-x variants zoom into this range - see docstring below


def build_background_pt_figure(
    pt: np.ndarray, weight: np.ndarray, x_log: bool, y_log: bool, n_bins: int
) -> Figure:
    """One axis-scale variant of the background jet_pt histogram figure.

    The linear-x variants are zoomed to [0, LINEAR_X_MAX_PT] - a linear axis
    spanning the full pooled range (up to a few TeV) squeezes every JZ slice
    boundary into a sliver near zero, which is the exact problem log-x is
    meant to avoid; zooming in is the only way a linear-x plot says anything
    useful. Binning is restricted to that window too, not just the axis
    limits, so the bin width - and thus the resolution you actually see -
    matches the zoomed range instead of being set by the full-range span.
    """
    if x_log:
        bins = np.logspace(np.log10(pt.min()), np.log10(pt.max()), n_bins)
    else:
        bins = np.linspace(0.0, LINEAR_X_MAX_PT, n_bins)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(pt, bins=bins, weights=weight, histtype="step", color="#4C72B0", linewidth=1.4)
    if x_log:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0.0, LINEAR_X_MAX_PT)
    if y_log:
        ax.set_yscale("log")
    ax.set_xlabel("jet_pt [GeV]")
    ax.set_ylabel(r"$\Sigma$ mcEventWeight / bin")
    ax.set_title(f"x {'log' if x_log else 'linear'}, y {'log' if y_log else 'linear'}")
    fig.tight_layout()
    return fig


def _filtered_background_pt(rows: ak.Array) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """This dataset's background jet_pt/mcEventWeight, finite and pt>0 only."""
    if len(rows) == 0:
        return None, None

    signal_mask = ak.to_numpy(rows["signal"]).astype(bool)
    pt = ak.to_numpy(rows["jet_pt"])[~signal_mask]
    weight = ak.to_numpy(rows["mcEventWeight"])[~signal_mask]
    finite = np.isfinite(pt) & (pt > 0) & np.isfinite(weight)
    pt = pt[finite]
    weight = weight[finite]
    return (pt, weight) if len(pt) > 0 else (None, None)


def render_background_pt_figures(rows: ak.Array, n_bins: int = 150) -> dict[str, Figure]:
    """
    mcEventWeight-weighted figures of background jet_pt, pooled across every
    JZ dataset, in all 4 combinations of linear/log x and y - so the
    axis-scale tradeoff can be judged directly instead of picking one:

    - log x matters because JZ pt-hat thresholds are roughly geometrically
      spaced and the pooled range spans a couple of decades - linear x gives
      the low-pt slice boundaries (most of the statistics) almost no
      resolution while wasting most of the axis on the sparse high-pt tail.
    - log y matters because the weighted spectrum falls steeply - linear y
      flattens everything but the lowest-pt slice into an invisible line.

    Weighted by the per-event mcEventWeight (see the "simple weighting"
    convention used elsewhere in this project - raw mcEventWeight, no
    xsec/lumi normalization layer), NOT smoothed by this code. JZ slices
    still aren't cross-section-weighted relative to each other (that's the
    follow-up work this plot exists to check), so the spectrum may still be
    jagged at slice boundaries - if the xsec weighting is done correctly,
    the pooled spectrum should come out smooth on its own. Artificially
    smoothing the plot here would hide that check.
    """
    pt, weight = _filtered_background_pt(rows)
    if pt is None:
        return {}

    return {
        f"x_{'log' if x_log else 'linear'}_y_{'log' if y_log else 'linear'}":
            build_background_pt_figure(pt, weight, x_log, y_log, n_bins)
        for x_log in (False, True)
        for y_log in (False, True)
    }


def render_dataset_figures(rows: ak.Array, label: str, color: str) -> dict[str, Figure]:
    """One weighted histogram figure per field, this (background/JZ) dataset's own rows only."""
    if len(rows) == 0:
        return {}
    arrays = derive_histogram_arrays(rows)
    weight = ak.to_numpy(rows["mcEventWeight"])
    return {
        field_name: build_histogram_figure(field_name, [(label, values, weight, color)])
        for field_name, values in arrays.items()
    }


def render_dataset_vs_background_figures(
    rows: ak.Array, label: str, background_rows: ak.Array
) -> dict[str, Figure]:
    """
    One weighted overlay per field: this signal dataset's own jets vs. the
    total pooled JZ background - used on signal-dataset pages, since a
    signal dataset no longer contains any background jets of its own to
    compare against (query.py/processing.py now keep only LLP-matched jets
    from signal datasets). Both sides use raw mcEventWeight: a single signal dataset is
    one dsid, so no cross-benchmark normalization is needed here (that only
    matters when pooling multiple signal dsids - see
    render_signal_vs_background_figures), and background is already
    correctly cross-section-normalized across JZ slices.
    """
    if len(rows) == 0:
        return {}
    arrays = derive_histogram_arrays(rows)
    weight = ak.to_numpy(rows["mcEventWeight"])
    background_arrays = derive_histogram_arrays(background_rows)
    background_weight = (
        ak.to_numpy(background_rows["mcEventWeight"]) if len(background_rows) > 0 else np.array([])
    )

    figures = {}
    for field_name, values in arrays.items():
        series = [(label, values, weight, "#DD8452")]
        if field_name in background_arrays:
            series.append(("background (all JZ)", background_arrays[field_name], background_weight, "#4C72B0"))
        figures[field_name] = build_histogram_figure(field_name, series)
    return figures


def render_signal_vs_background_figures(aggregate_rows: ak.Array) -> dict[str, Figure]:
    """
    All signal benchmarks combined vs. all JZ background combined, one
    weighted overlay per field - the top-level check that the fetch is
    producing sane, comparable signal and background populations.

    Signal is weighted by mcEventWeight normalized per-dsid
    (per_dsid_normalized_weight) so the many benchmark points combine
    fairly despite their wildly different absolute weight scales.
    Background is weighted by raw mcEventWeight, since JZ slices are
    already correctly cross-section-normalized relative to each other (see
    render_background_pt_figures).
    """
    if len(aggregate_rows) == 0:
        return {}

    is_signal = ak.to_numpy(aggregate_rows["signal"]).astype(bool)
    signal_rows = aggregate_rows[is_signal]
    background_rows = aggregate_rows[~is_signal]

    signal_weight = per_dsid_normalized_weight(signal_rows) if len(signal_rows) > 0 else np.array([])
    background_weight = (
        ak.to_numpy(background_rows["mcEventWeight"]) if len(background_rows) > 0 else np.array([])
    )
    signal_arrays = derive_histogram_arrays(signal_rows)
    background_arrays = derive_histogram_arrays(background_rows)

    figures = {}
    for field_name in HISTOGRAM_FIELDS:
        series = []
        if field_name in signal_arrays:
            series.append(("signal (all benchmarks)", signal_arrays[field_name], signal_weight, "#DD8452"))
        if field_name in background_arrays:
            series.append(("background (all JZ)", background_arrays[field_name], background_weight, "#4C72B0"))
        figures[field_name] = build_histogram_figure(field_name, series)
    return figures


def _summary_table_rows(summary: DatasetSummary) -> list[tuple[str, str]]:
    """The (label, value) pairs for the PDF table page.

    Warnings are deliberately not included here - the PDF table page renders
    them as their own separate, colored text block below the table rather
    than just another row.
    """
    return [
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


def _add_pdf_table_page(pdf: PdfPages, title: str, summary: DatasetSummary) -> None:
    """One PDF page: a dataset's title + its summary table, as a matplotlib table."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axis("off")
    ax.set_title(title, fontsize=14, loc="left")
    table = ax.table(
        cellText=[[key, value] for key, value in _summary_table_rows(summary)],
        cellLoc="left",
        colWidths=[0.4, 0.6],
        loc="upper center",
        edges="horizontal",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    if summary.warnings:
        warning_text = "\n".join(f"⚠ {w}" for w in summary.warnings)
        fig.text(0.08, 0.15, warning_text, color="#8a6d00", fontsize=9, va="top")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def render_pdf_report(
    aggregate_summary: DatasetSummary,
    aggregate_rows: ak.Array,
    dataset_summaries: list[DatasetSummary],
    dataset_rows: list[ak.Array],
    output_dir: Path,
    pdf_path: Path,
) -> None:
    """Build the PDF report: a title page, the pooled signal-vs-background
    overview, the background-pt spectrum pages, then one table page + one
    histogram page per dataset (aggregate first; signal-dataset pages are
    overlaid against the total pooled background, since a signal dataset no
    longer carries any background jets of its own - see
    render_dataset_vs_background_figures). PdfPages has no layout engine, so
    each matplotlib figure it's handed becomes exactly one page.
    """
    is_signal_mask = (
        ak.to_numpy(aggregate_rows["signal"]).astype(bool)
        if len(aggregate_rows) > 0
        else np.array([], dtype=bool)
    )
    background_rows = aggregate_rows[~is_signal_mask] if len(aggregate_rows) > 0 else aggregate_rows

    with PdfPages(pdf_path) as pdf:
        title_fig = plt.figure(figsize=(8.5, 5.5))
        title_fig.text(0.5, 0.6, "Fetch check report", ha="center", fontsize=22)
        title_fig.text(0.5, 0.5, str(output_dir), ha="center", fontsize=10, color="#666")
        title_fig.text(
            0.5, 0.43, f"{len(dataset_summaries)} datasets", ha="center", fontsize=10, color="#666"
        )
        pdf.savefig(title_fig)
        plt.close(title_fig)

        for fig in render_signal_vs_background_figures(aggregate_rows).values():
            pdf.savefig(fig)
            plt.close(fig)

        for fig in render_background_pt_figures(aggregate_rows).values():
            pdf.savefig(fig)
            plt.close(fig)

        _add_pdf_table_page(pdf, "All datasets", aggregate_summary)

        for summary, rows in zip(dataset_summaries, dataset_rows):
            _add_pdf_table_page(pdf, summary.label, summary)
            if summary.is_signal:
                figures = render_dataset_vs_background_figures(rows, summary.label, background_rows)
            else:
                figures = render_dataset_figures(rows, summary.label, "#4C72B0")
            for fig in figures.values():
                pdf.savefig(fig)
                plt.close(fig)


@app.command()
def check(
    output_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Directory containing fetch's output parquet files"
    ),
    report: Path = typer.Option(
        Path("fetch_check_report.pdf"),
        "--report",
        "-r",
        help="Where to write the PDF report",
    ),
):
    """Validate fetch's output parquet files and write a PDF report."""
    console.print()
    console.print("Welcome to CalRatio BDT Fetch Check!", style="bold cyan", justify="center")
    console.print()

    stems = discover_dataset_stems(output_dir)
    if not stems:
        console.print(f"[yellow]No dataset parquet files found in {output_dir}[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"Found {len(stems)} datasets in {output_dir}")

    dataset_summaries: list[DatasetSummary] = []
    dataset_rows: list[ak.Array] = []

    with console.status("Reading and summarizing datasets...", spinner="dots"):
        for stem in stems:
            rows, meta = load_dataset(output_dir, stem)
            label = meta.get("tag", stem)
            summary = summarize_dataset(label, rows, meta)
            dataset_summaries.append(summary)
            dataset_rows.append(rows)

    non_empty_rows = [rows for rows in dataset_rows if len(rows) > 0]
    aggregate_rows = ak.concatenate(non_empty_rows) if non_empty_rows else ak.Array([])
    aggregate_meta = {
        "n_events": sum(s.n_events for s in dataset_summaries),
        "n_jets": sum(s.n_jets for s in dataset_summaries),
        "sum_weight_train": sum(s.sum_weight_train for s in dataset_summaries),
        "sum_weight_val": sum(s.sum_weight_val for s in dataset_summaries),
        "sum_weight_total": sum(s.sum_weight_total for s in dataset_summaries),
    }
    aggregate_summary = summarize_dataset("All datasets", aggregate_rows, aggregate_meta)

    n_warnings = sum(len(s.warnings) for s in dataset_summaries)
    if n_warnings:
        console.print(f"[yellow]⚠ {n_warnings} warning(s) found across {len(stems)} datasets[/yellow]")
    else:
        console.print("[green]✓[/green] No issues found")

    render_pdf_report(
        aggregate_summary, aggregate_rows, dataset_summaries, dataset_rows, output_dir, report
    )
    console.print(f"[green]✓[/green] Report written to {report.resolve()}")


if __name__ == "__main__":
    app()
