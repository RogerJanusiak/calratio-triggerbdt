"""
Check for CalRatio BDT training data.

Scans the parquet files a `rjbdt fetch` run produced in a directory,
summarizes each dataset (event/jet counts, signal/background split,
GEV/CalRatio pass counts, and sanity-check warnings), and writes a single
self-contained HTML report: a dropdown picks a sample (or the pooled "All
datasets" view) and shows that sample's summary table and histograms.

`write_check_report` is called automatically by `rjbdt fetch` itself (see
fetch/fetch.py) once every dataset in the run has been fetched - there is no
separate `rjbdt fetch check` command.
"""

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import
from matplotlib.figure import Figure  # noqa: E402

from core.report import HTML_STYLE, build_background_pt_figure, figure_to_data_uri  # noqa: E402
from core.weighting import (  # noqa: E402
    cross_section_weight,
    per_dsid_normalized_weight,
    sum_of_weights_from_fetch_output,
    with_sum_of_weights,
)

console = Console()


def _make_progress() -> Progress:
    """The same spinner + bar + count + elapsed-time layout used by `rjbdt fetch`'s
    own per-dataset progress bar, for a consistent look across both commands."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )

# The report page is dark (see HTML_STYLE - the palette is lifted from
# tryservicex.org), so the figures have to be dark too: matplotlib's default
# white canvas would punch a glaring white hole in every panel.
plt.rcParams.update(
    {
        "figure.facecolor": "#26292d",
        "axes.facecolor": "#1b1e21",
        "savefig.facecolor": "#26292d",
        "text.color": "#edeff1",
        "axes.labelcolor": "#c6ced6",
        "axes.edgecolor": "#4a5259",
        "axes.titlecolor": "#edeff1",
        "xtick.color": "#c6ced6",
        "ytick.color": "#c6ced6",
        "grid.color": "#3a3f45",
        "legend.facecolor": "#26292d",
        "legend.edgecolor": "#4a5259",
        "legend.labelcolor": "#edeff1",
    }
)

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
    "n_tracks",
    "min_track_score",
    "max_track_score",
    "mean_track_score",
    "min_track_dr",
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
        sum_weight_total=meta.get("sum_weight_total", 0.0),
        warnings=warnings,
    )


def _cut_region_summary(rows: ak.Array, label: str) -> DatasetSummary:
    """Summary table for a post-hoc jet selection (e.g. jets failing the
    CalRatio cut), as opposed to a whole fetched dataset.

    Reuses summarize_dataset's jet-level stats, but n_events/sum_weight_total
    come from this subset itself (deduped to one row per event via
    _first_occurrence_mask - see its docstring) rather than a fetch-time
    sidecar, since a cut region has no sidecar of its own.
    """
    if len(rows) == 0:
        return summarize_dataset(label, rows, {})
    event_mask = _first_occurrence_mask(rows)
    return summarize_dataset(
        label,
        rows,
        {
            "n_events": int(event_mask.sum()),
            "sum_weight_total": float(ak.to_numpy(rows["mcEventWeight"])[event_mask].sum()),
        },
    )


def _first_occurrence_mask(rows: ak.Array) -> np.ndarray:
    """Boolean mask picking one row per unique (dsid, event_idx) pair.

    `rows` is one row per surviving jet, and event-level fields (like `mu`)
    are broadcast to every jet of their event (see processing.py's
    `per_event`). Histogramming such a field straight off `rows` would
    implicitly reweight it by each event's surviving-jet count - use this
    mask to dedup back down to one row per event first.
    """
    dsid = ak.to_numpy(rows["dsid"]).astype(np.int64)
    event_idx = ak.to_numpy(rows["event_idx"]).astype(np.int64)
    _, first_indices = np.unique(np.stack([dsid, event_idx], axis=1), axis=0, return_index=True)
    mask = np.zeros(len(rows), dtype=bool)
    mask[first_indices] = True
    return mask


def derive_histogram_arrays(rows: ak.Array) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Flat numpy array per histogram field, including the derived
    n_nearby_tracks, plus the event_mask needed to weight `mu` correctly
    (see `_first_occurrence_mask` - `mu` is event-level, not per-jet, so it's
    deduped to one entry per event here rather than left one-per-jet)."""
    if len(rows) == 0:
        return {}, np.array([], dtype=bool)

    event_mask = _first_occurrence_mask(rows)
    arrays = {}
    for field_name in HISTOGRAM_FIELDS:
        if field_name == "n_nearby_tracks":
            arrays[field_name] = ak.to_numpy(ak.num(rows["track_pt"], axis=1))
        elif field_name == "mu":
            arrays[field_name] = ak.to_numpy(rows[field_name])[event_mask]
        else:
            arrays[field_name] = ak.to_numpy(rows[field_name])
    return arrays, event_mask


def build_histogram_figure(
    field_name: str, series: list[tuple[str, np.ndarray, np.ndarray, str]], y_log: bool = False
) -> Figure:
    """One field's mcEventWeight-weighted, density-normalized histogram, with
    one or more overlaid series as (label, values, weights, color).

    Each series also gets its per-bin statistical uncertainty overlaid -
    sqrt(sum(w_i^2)) in that bin, scaled by the same (total_weight * bin_width)
    factor the density normalization itself uses - so an apparent
    signal/background separation can be told apart from a bin-to-bin
    fluctuation, especially in smaller populations like the cut-region plots.
    """
    fig, ax = plt.subplots(figsize=(5, 3.2))
    with np.errstate(invalid="ignore"):  # an empty series draws nothing
        for label, values, weights, color in series:
            if len(values) == 0:
                continue
            counts, edges, _ = ax.hist(
                values, bins=40, weights=weights, density=True, alpha=0.6, label=label, color=color
            )
            finite = np.isfinite(values)
            finite_weights = weights[finite]
            total_weight = finite_weights.sum()
            if finite_weights.size == 0 or total_weight == 0:
                continue
            sum_sq_weight, _ = np.histogram(values[finite], bins=edges, weights=finite_weights**2)
            bin_widths = np.diff(edges)
            errs = np.sqrt(sum_sq_weight) / (total_weight * bin_widths)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.errorbar(centers, counts, yerr=errs, fmt="none", ecolor=color, elinewidth=1, capsize=2)
    if y_log:
        ax.set_yscale("log")
    ax.set_xlabel(field_name)
    ax.set_ylabel("weighted density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _add_histogram_figures(
    figures: dict[str, Figure], field_name: str, series: list[tuple[str, np.ndarray, np.ndarray, str]]
) -> None:
    """Adds one histogram figure for field_name, plus a log-y variant too for
    jet_pt specifically - the weighted spectrum falls steeply enough that a
    linear y-axis alone hides the tail (same reasoning as the background
    jet_pt figures below), so both are kept rather than replacing one with
    the other.
    """
    figures[field_name] = build_histogram_figure(field_name, series)
    if field_name == "jet_pt":
        figures[f"{field_name} (log y)"] = build_histogram_figure(field_name, series, y_log=True)


def _leading_jet_rows(rows: ak.Array) -> ak.Array:
    """The highest-pt jet row of each event, with events keyed by (dsid,
    runNumber, eventNumber) - event_idx alone repeats across datasets that
    share a dsid (e.g. different MC campaigns)."""
    dsid = ak.to_numpy(rows["dsid"])
    run = ak.to_numpy(rows["runNumber"])
    event = ak.to_numpy(rows["eventNumber"])
    order = np.lexsort((-ak.to_numpy(rows["jet_pt"]), event, run, dsid))
    dsid, run, event = dsid[order], run[order], event[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (dsid[1:] != dsid[:-1]) | (run[1:] != run[:-1]) | (event[1:] != event[:-1])
    return rows[order[first]]


def _filtered_background_pt_by_tag(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0, leading_only: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Background jet_pt/cross-section weight, finite and pt>0 only, grouped
    by JZ tag - so the stacked background jet_pt figure can show each
    slice's contribution rather than just the pooled total. With
    `leading_only`, each event contributes only its leading jet."""
    if len(rows) == 0:
        return {}

    signal_mask = ak.to_numpy(rows["signal"]).astype(bool)
    bg = rows[~signal_mask]
    if len(bg) == 0:
        return {}
    if leading_only:
        bg = _leading_jet_rows(bg)

    pt = ak.to_numpy(bg["jet_pt"])
    weight = cross_section_weight(bg, background_xsec, luminosity_fb)
    tag = ak.to_numpy(bg["tag"])
    finite = np.isfinite(pt) & (pt > 0) & np.isfinite(weight)
    pt, weight, tag = pt[finite], weight[finite], tag[finite]
    if len(pt) == 0:
        return {}

    return {
        one_tag: (pt[tag == one_tag], weight[tag == one_tag])
        for one_tag in sorted(set(tag.tolist()))
    }


def render_background_pt_figures(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0, n_bins: int = 150
) -> dict[str, Figure]:
    """
    Cross-section-weighted figures of background jet_pt, stacked by JZ
    dataset, in all 4 combinations of linear/log x and y - so the axis-scale
    tradeoff can be judged directly instead of picking one - plus two more
    log-x/log-y variants with progressively more of the low-pt-hat slices
    excluded (see the comment below).

    - log x matters because JZ pt-hat thresholds are roughly geometrically
      spaced and the pooled range spans a couple of decades - linear x gives
      the low-pt slice boundaries (most of the statistics) almost no
      resolution while wasting most of the axis on the sparse high-pt tail.
    - log y matters because the weighted spectrum falls steeply - linear y
      flattens everything but the lowest-pt slice into an invisible line.

    Weighted by cross_section_weight (see samples.yaml's background_xsec),
    NOT smoothed by this code - if the xsec weighting is done correctly, the
    total (the stack's outer envelope) should come out smooth on its own
    even though the individual slices aren't. Artificially smoothing the
    plot here would hide a broken normalization instead of showing it.
    """
    pt_by_tag = _filtered_background_pt_by_tag(rows, background_xsec, luminosity_fb)
    if not pt_by_tag:
        return {}

    figures = {
        f"x_{'log' if x_log else 'linear'}_y_{'log' if y_log else 'linear'}":
            build_background_pt_figure(pt_by_tag, x_log, y_log, n_bins)
        for x_log in (False, True)
        for y_log in (False, True)
    }

    # The lowest pt-hat slices carry by far the most weight (highest cross
    # section), which on a log-log plot can visually swamp the higher
    # slices even though they're already individually visible in the stack -
    # these variants progressively drop them so the remaining slices' own
    # shape is easier to read: JZ0 alone first, then JZ0-2 together.
    for key, excluded_tags in (
        ("x_log_y_log_excl_JZ0", {"JZ0"}),
        ("x_log_y_log_excl_JZ0_JZ1_JZ2", {"JZ0", "JZ1", "JZ2"}),
    ):
        pt_by_tag_excl = {tag: v for tag, v in pt_by_tag.items() if tag not in excluded_tags}
        if pt_by_tag_excl:
            figures[key] = build_background_pt_figure(
                pt_by_tag_excl, x_log=True, y_log=True, n_bins=n_bins
            )

    return figures


def render_leading_background_pt_figure(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0, n_bins: int = 150
) -> Optional[Figure]:
    """Log-log cross-section-weighted leading jet_pt, stacked by JZ dataset.

    One entry per event, so each slice should sit mostly inside its own
    truth pt-hat range and hand off cleanly to the next - the standard check
    that the JZ slices stitch together. Unlike the every-jet figures, the
    soft subleading/pileup jets every event carries don't pile up at low pt.
    """
    pt_by_tag = _filtered_background_pt_by_tag(rows, background_xsec, luminosity_fb, leading_only=True)
    if not pt_by_tag:
        return None
    return build_background_pt_figure(
        pt_by_tag, x_log=True, y_log=True, n_bins=n_bins, xlabel="leading jet_pt [GeV]"
    )


def render_dataset_figures(rows: ak.Array, label: str, color: str) -> dict[str, Figure]:
    """One weighted histogram figure per field, this (background/JZ) dataset's own rows only."""
    if len(rows) == 0:
        return {}
    arrays, event_mask = derive_histogram_arrays(rows)
    weight = ak.to_numpy(rows["mcEventWeight"])
    figures: dict[str, Figure] = {}
    for field_name, values in arrays.items():
        w = weight[event_mask] if field_name == "mu" else weight
        _add_histogram_figures(figures, field_name, [(label, values, w, color)])
    return figures


def render_dataset_vs_background_figures(
    rows: ak.Array,
    label: str,
    background_rows: ak.Array,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
) -> dict[str, Figure]:
    """
    One weighted overlay per field: this signal dataset's own jets vs. the
    total pooled JZ background - used on signal-dataset pages, since a
    signal dataset no longer contains any background jets of its own to
    compare against (query.py/processing.py now keep only LLP-matched jets
    from signal datasets). The signal side uses raw mcEventWeight: a single
    signal dataset is one dsid, so no cross-benchmark normalization is
    needed here (that only matters when pooling multiple signal dsids - see
    render_signal_vs_background_figures). The background side uses
    cross_section_weight, since it pools multiple JZ slices.
    """
    if len(rows) == 0:
        return {}
    arrays, event_mask = derive_histogram_arrays(rows)
    weight = ak.to_numpy(rows["mcEventWeight"])
    background_arrays, background_event_mask = derive_histogram_arrays(background_rows)
    background_weight = (
        cross_section_weight(background_rows, background_xsec, luminosity_fb)
        if len(background_rows) > 0 else np.array([])
    )

    figures: dict[str, Figure] = {}
    for field_name, values in arrays.items():
        w = weight[event_mask] if field_name == "mu" else weight
        series = [(label, values, w, "#DD8452")]
        if field_name in background_arrays:
            bg_w = background_weight[background_event_mask] if field_name == "mu" else background_weight
            series.append(("background (all JZ)", background_arrays[field_name], bg_w, "#4C72B0"))
        _add_histogram_figures(figures, field_name, series)
    return figures


def render_signal_vs_background_figures(
    aggregate_rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0
) -> dict[str, Figure]:
    """
    All signal benchmarks combined vs. all JZ background combined, one
    weighted overlay per field - the top-level check that the fetch is
    producing sane, comparable signal and background populations.

    Signal is weighted by mcEventWeight normalized per-dsid
    (per_dsid_normalized_weight) so the many benchmark points combine
    fairly despite their wildly different absolute weight scales.
    Background is weighted by cross_section_weight, since JZ slices need
    cross-section normalization to be comparable to each other (see
    render_background_pt_figures).
    """
    if len(aggregate_rows) == 0:
        return {}

    is_signal = ak.to_numpy(aggregate_rows["signal"]).astype(bool)
    signal_rows = aggregate_rows[is_signal]
    background_rows = aggregate_rows[~is_signal]

    signal_weight = per_dsid_normalized_weight(signal_rows) if len(signal_rows) > 0 else np.array([])
    background_weight = (
        cross_section_weight(background_rows, background_xsec, luminosity_fb)
        if len(background_rows) > 0 else np.array([])
    )
    signal_arrays, signal_event_mask = derive_histogram_arrays(signal_rows)
    background_arrays, background_event_mask = derive_histogram_arrays(background_rows)

    figures: dict[str, Figure] = {}
    for field_name in HISTOGRAM_FIELDS:
        series = []
        if field_name in signal_arrays:
            sig_w = signal_weight[signal_event_mask] if field_name == "mu" else signal_weight
            series.append(("signal (all benchmarks)", signal_arrays[field_name], sig_w, "#DD8452"))
        if field_name in background_arrays:
            bg_w = background_weight[background_event_mask] if field_name == "mu" else background_weight
            series.append(("background (all JZ)", background_arrays[field_name], bg_w, "#4C72B0"))
        _add_histogram_figures(figures, field_name, series)
    return figures


def _summary_table_rows(summary: DatasetSummary) -> list[tuple[str, str]]:
    """The (label, value) pairs for a sample's summary table.

    Warnings are deliberately not included here - the report renders them as
    their own separate, colored block below the table rather than just
    another row.
    """
    return [
        ("Events", f"{summary.n_events:,}"),
        ("Jets", f"{summary.n_jets:,}"),
        ("Signal-labeled jets", f"{summary.n_signal_jets:,}"),
        ("Background-labeled jets", f"{summary.n_background_jets:,}"),
        ("Passes GEV", f"{summary.n_passes_gev:,}"),
        ("Passes CalRatio", f"{summary.n_passes_calratio:,}"),
        ("Passes both", f"{summary.n_passes_both:,}"),
        ("Sum weight (total)", f"{summary.sum_weight_total:.4g}"),
    ]


def _summary_table_html(summary: DatasetSummary) -> str:
    """A sample's summary table, plus its warnings block if it has any."""
    rows = "\n".join(
        f"      <tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>"
        for key, value in _summary_table_rows(summary)
    )
    table = f"    <table>\n{rows}\n    </table>"
    if not summary.warnings:
        return table
    warnings = "<br>".join(f"⚠ {html.escape(w)}" for w in summary.warnings)
    return f'{table}\n    <div class="warnings">{warnings}</div>'


def _plots_html(figures: dict[str, Figure]) -> str:
    """A sample's figures as an inline grid, one captioned image per figure."""
    if not figures:
        return '  <div class="card"><p class="empty">No plots for this sample.</p></div>'
    cells = "\n".join(
        f'      <figure><img src="{figure_to_data_uri(fig)}" alt="{html.escape(name)}">'
        f"<figcaption>{html.escape(name)}</figcaption></figure>"
        for name, fig in figures.items()
    )
    return f'  <div class="card">\n    <div class="plots">\n{cells}\n    </div>\n  </div>'


def _panel_html(
    key: str, title: str, summary: DatasetSummary, figures: dict[str, Figure], kind: str = ""
) -> str:
    """One dropdown-selectable panel: a sample's heading, table and plots."""
    badge = (
        f'<span class="badge badge--{kind}">{html.escape(kind)}</span>' if kind else ""
    )
    return (
        f'<section class="panel" id="panel-{html.escape(key)}">\n'
        f'  <div class="card">\n'
        f"    <h2>{html.escape(title)}{badge}</h2>\n"
        f"{_summary_table_html(summary)}\n"
        f"  </div>\n"
        f"{_plots_html(figures)}\n"
        f"</section>"
    )


HTML_SCRIPT = """
  const select = document.getElementById("sample-select");
  function show(key) {
    document.querySelectorAll(".panel").forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "panel-" + key);
    });
  }
  select.addEventListener("change", function () { show(select.value); });
  show(select.value);
"""


def render_html_report(
    aggregate_summary: DatasetSummary,
    aggregate_rows: ak.Array,
    dataset_summaries: list[DatasetSummary],
    dataset_rows: list[ak.Array],
    output_dir: Path,
    html_path: Path,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
) -> None:
    """Build the self-contained HTML report.

    One panel per sample, all inlined in a single file, with a dropdown
    switching between them: "All datasets" holds the pooled
    signal-vs-background overview plus the background-pt spectrum variants,
    "CalRatio cut region (failed)" holds the same pooled overview restricted
    to jets that failed the CalRatio cut (high EMF - see
    processing.py's compute_calratio_mask), so a real signal/background
    separation in that smaller, cut-away population can be judged against its
    statistical error bars (every histogram in this report carries them - see
    build_histogram_figure) rather than mistaken for a bin-to-bin
    fluctuation, and each dataset gets its own panel (signal datasets are
    overlaid against the total pooled background, since a signal dataset no
    longer carries any background jets of its own - see
    render_dataset_vs_background_figures).

    Panels are keyed by index rather than by label, since labels come from
    dataset metadata and aren't guaranteed to be unique or safe as HTML ids.
    """
    is_signal_mask = (
        ak.to_numpy(aggregate_rows["signal"]).astype(bool)
        if len(aggregate_rows) > 0
        else np.array([], dtype=bool)
    )
    background_rows = aggregate_rows[~is_signal_mask] if len(aggregate_rows) > 0 else aggregate_rows

    options = ['    <option value="all">All datasets</option>']
    panels: list[str] = []

    with _make_progress() as progress:
        task = progress.add_task("Building report", total=2 + len(dataset_summaries))

        progress.update(task, description="All datasets")
        aggregate_figures = {
            **render_signal_vs_background_figures(aggregate_rows, background_xsec, luminosity_fb),
            **{
                f"background jet_pt ({name.replace('_', ' ')})": fig
                for name, fig in render_background_pt_figures(
                    aggregate_rows, background_xsec, luminosity_fb
                ).items()
            },
        }
        leading_pt_figure = render_leading_background_pt_figure(aggregate_rows, background_xsec, luminosity_fb)
        if leading_pt_figure is not None:
            aggregate_figures["background leading jet_pt (x log y log)"] = leading_pt_figure
        panels.append(_panel_html("all", "All datasets", aggregate_summary, aggregate_figures))
        progress.advance(task)

        progress.update(task, description="CalRatio cut region")
        failed_calratio_mask = (
            ~ak.to_numpy(aggregate_rows["passes_calratio"]).astype(bool)
            if len(aggregate_rows) > 0
            else np.array([], dtype=bool)
        )
        failed_calratio_rows = aggregate_rows[failed_calratio_mask] if len(aggregate_rows) > 0 else aggregate_rows
        failed_calratio_summary = _cut_region_summary(
            failed_calratio_rows, "CalRatio cut region (failed)"
        )
        failed_calratio_figures = render_signal_vs_background_figures(
            failed_calratio_rows, background_xsec, luminosity_fb
        )
        options.append(
            '    <option value="cut_region_calratio">CalRatio cut region (failed)</option>'
        )
        panels.append(
            _panel_html(
                "cut_region_calratio",
                "CalRatio cut region (failed jets)",
                failed_calratio_summary,
                failed_calratio_figures,
            )
        )
        progress.advance(task)

        for i, (summary, rows) in enumerate(zip(dataset_summaries, dataset_rows)):
            progress.update(task, description=summary.label)
            if summary.is_signal:
                figures = render_dataset_vs_background_figures(
                    rows, summary.label, background_rows, background_xsec, luminosity_fb
                )
            else:
                figures = render_dataset_figures(rows, summary.label, "#4C72B0")
            key = f"ds-{i}"
            kind = "signal" if summary.is_signal else "background"
            options.append(
                f'    <option value="{key}">{html.escape(summary.label)} ({kind})</option>'
            )
            panels.append(_panel_html(key, summary.label, summary, figures, kind))
            progress.advance(task)

    n_warnings = sum(len(s.warnings) for s in dataset_summaries)
    warning_note = (
        f"{n_warnings} warning(s) across all datasets" if n_warnings else "No issues found"
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fetch check report</title>
<style>{HTML_STYLE}</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">fetch check</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Fetch check report</h1>
    <div class="meta">{html.escape(str(output_dir))}</div>
    <div class="meta">{len(dataset_summaries)} datasets &middot; {warning_note}</div>
  </div>
</div>
<div class="picker">
  <div class="wrap">
    <label for="sample-select">Sample</label>
    <select id="sample-select">
{chr(10).join(options)}
    </select>
  </div>
</div>
<main>
  <div class="wrap">
{chr(10).join(panels)}
  </div>
</main>
<script>{HTML_SCRIPT}</script>
</body>
</html>
"""
    html_path.write_text(document, encoding="utf-8")


def write_check_report(
    output_dir: Path,
    report_path: Path,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
) -> Optional[tuple[int, int]]:
    """
    Scan `rjbdt fetch`'s output parquet files in `output_dir` and write the
    self-contained HTML report to `report_path`.

    `background_xsec`/`luminosity_fb` are forwarded to cross_section_weight
    for the background-pt and signal-vs-background figures - see
    samples.yaml's `background_xsec` table and FetchConfig.luminosity_fb.

    Returns `(n_datasets, n_warnings)`, or `None` if `output_dir` has no
    fetch output to report on yet - a no-op rather than an error, since this
    runs automatically at the end of every `rjbdt fetch` (see fetch/fetch.py)
    and an empty output directory there isn't itself a failure.
    """
    stems = discover_dataset_stems(output_dir)
    if not stems:
        return None
    background_xsec = with_sum_of_weights(background_xsec, sum_of_weights_from_fetch_output(output_dir))

    dataset_summaries: list[DatasetSummary] = []
    dataset_rows: list[ak.Array] = []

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
        "sum_weight_total": sum(s.sum_weight_total for s in dataset_summaries),
    }
    aggregate_summary = summarize_dataset("All datasets", aggregate_rows, aggregate_meta)

    render_html_report(
        aggregate_summary,
        aggregate_rows,
        dataset_summaries,
        dataset_rows,
        output_dir,
        report_path,
        background_xsec,
        luminosity_fb,
    )

    n_warnings = sum(len(s.warnings) for s in dataset_summaries)
    return len(stems), n_warnings
