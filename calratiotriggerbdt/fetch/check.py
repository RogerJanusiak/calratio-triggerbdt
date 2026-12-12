import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import
from matplotlib.figure import Figure  # noqa: E402

from rich.progress import Progress

from calratiotriggerbdt.core.report import SAMPLE_PICKER_SCRIPT, HTML_STYLE, build_background_pt_figure, figure_to_data_uri  # noqa: E402
from calratiotriggerbdt.core.weighting import (  # noqa: E402
    cross_section_weight,
    per_dsid_normalized_weight,
    sum_of_weights_from_fetch_output,
    with_sum_of_weights,
)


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
    stems = set()
    for p in output_dir.glob("*.parquet"):
        m = CHUNK_RE.match(p.name)
        if m:
            stems.add(m.group(1))
    return sorted(stems)


def load_dataset(output_dir: Path, stem: str) -> tuple[ak.Array, dict]:
    chunk_files = sorted(output_dir.glob(f"{stem}_[0-9][0-9][0-9].parquet"))
    rows = ak.concatenate([ak.from_parquet(f) for f in chunk_files]) if chunk_files else ak.Array([])

    meta_path = output_dir / f"{stem}_n_events.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return rows, meta


@dataclass
class DatasetSummary:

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
    """Boolean mask picking one row per unique (dsid, event_idx) pair."""
    dsid = ak.to_numpy(rows["dsid"]).astype(np.int64)
    event_idx = ak.to_numpy(rows["event_idx"]).astype(np.int64)
    _, first_indices = np.unique(np.stack([dsid, event_idx], axis=1), axis=0, return_index=True)
    mask = np.zeros(len(rows), dtype=bool)
    mask[first_indices] = True
    return mask


def derive_histogram_arrays(rows: ak.Array) -> tuple[dict[str, np.ndarray], np.ndarray]:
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
    fig, ax = plt.subplots(figsize=(5, 3.2))
    with np.errstate(invalid="ignore"):
        for label, values, weights, color in series:
            if len(values) == 0:
                continue
            finite = np.isfinite(values)
            if not finite.any():
                continue
            values, weights = values[finite], weights[finite]
            counts, edges, _ = ax.hist(
                values, bins=40, weights=weights, density=True, alpha=0.6, label=label, color=color
            )
            total_weight = weights.sum()
            if total_weight == 0:
                continue
            sum_sq_weight, _ = np.histogram(values, bins=edges, weights=weights**2)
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
    figures[field_name] = build_histogram_figure(field_name, series)
    if field_name == "jet_pt":
        figures[f"{field_name} (log y)"] = build_histogram_figure(field_name, series, y_log=True)


def _from_background_dataset(rows: ak.Array) -> np.ndarray:
    return ak.to_numpy(rows["is_signal"]) == 0


def _background_leading_truth_pt_by_tag(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if len(rows) == 0:
        return {}

    bg = rows[_from_background_dataset(rows)]
    if len(bg) == 0:
        return {}
    bg = bg[_first_occurrence_mask(bg)]

    pt = ak.to_numpy(bg["leading_truth_jet_pt"])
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


def render_background_pt_figure(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0, n_bins: int = 150
) -> Optional[Figure]:
    pt_by_tag = _background_leading_truth_pt_by_tag(rows, background_xsec, luminosity_fb)
    if not pt_by_tag:
        return None
    return build_background_pt_figure(
        pt_by_tag, x_log=True, y_log=True, n_bins=n_bins, xlabel="leading truth jet_pt [GeV]"
    )


def _histograms(groups):
    series = {field: [] for field in HISTOGRAM_FIELDS}
    for label, rows, weights, color in groups:
        arrays, event_mask = derive_histogram_arrays(rows)
        for field, values in arrays.items():
            field_weights = weights[event_mask] if field == "mu" else weights
            series[field].append((label, values, field_weights, color))
    figures = {}
    for field, overlays in series.items():
        _add_histogram_figures(figures, field, overlays)
    return figures


def _background_group(rows, background_xsec, luminosity_fb):
    weights = cross_section_weight(rows, background_xsec, luminosity_fb) if len(rows) else np.array([])
    return "background (all JZ)", rows, weights, "#4C72B0"


def render_dataset_figures(rows: ak.Array, label: str, color: str) -> dict[str, Figure]:
    if not len(rows):
        return {}
    return _histograms([(label, rows, ak.to_numpy(rows["mcEventWeight"]), color)])


def render_dataset_vs_background_figures(
    rows: ak.Array, label: str, background_rows: ak.Array, background_xsec: dict, luminosity_fb: float = 1.0,
) -> dict[str, Figure]:
    if not len(rows):
        return {}
    return _histograms([
        (label, rows, ak.to_numpy(rows["mcEventWeight"]), "#DD8452"),
        _background_group(background_rows, background_xsec, luminosity_fb),
    ])


def render_signal_vs_background_figures(
    aggregate_rows: ak.Array, background_xsec: dict, luminosity_fb: float = 1.0,
) -> dict[str, Figure]:
    if not len(aggregate_rows):
        return {}
    signal = aggregate_rows[ak.to_numpy(aggregate_rows["signal"]).astype(bool)]
    background = aggregate_rows[_from_background_dataset(aggregate_rows)]
    weights = per_dsid_normalized_weight(signal) if len(signal) else np.array([])
    return _histograms([
        ("signal (all benchmarks)", signal, weights, "#DD8452"),
        _background_group(background, background_xsec, luminosity_fb),
    ])


def _summary_table_rows(summary: DatasetSummary) -> list[tuple[str, str]]:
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
    background_rows = (
        aggregate_rows[_from_background_dataset(aggregate_rows)]
        if len(aggregate_rows) > 0
        else aggregate_rows
    )

    options = ['    <option value="all">All datasets</option>']
    panels: list[str] = []

    with Progress() as progress:
        task = progress.add_task("Plotting all datasets", total=2 + len(dataset_summaries))
        aggregate_figures = render_signal_vs_background_figures(aggregate_rows, background_xsec, luminosity_fb)
        background_pt_figure = render_background_pt_figure(aggregate_rows, background_xsec, luminosity_fb)
        if background_pt_figure is not None:
            aggregate_figures["background leading truth jet_pt"] = background_pt_figure
        panels.append(_panel_html("all", "All datasets", aggregate_summary, aggregate_figures))

        progress.advance(task)
        progress.update(task, description="Plotting CalRatio cut region")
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
            progress.update(task, description=f"Plotting {summary.label}")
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
<title>Fetch report</title>
<style>{HTML_STYLE}</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">fetch</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Fetch report</h1>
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
<script>{SAMPLE_PICKER_SCRIPT}</script>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(document, encoding="utf-8")


def write_check_report(
    output_dir: Path,
    report_path: Path,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
) -> Optional[tuple[int, int]]:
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
