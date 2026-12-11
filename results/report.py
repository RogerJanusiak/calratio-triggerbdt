import html
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from core.report import build_prebinned_background_pt_figure, write_report
from results.utils import colors
from core.config import parse_dataset


def build_roc_figure(scan: dict, score_cuts: np.ndarray) -> Figure:
    import matplotlib.pyplot as plt

    signal_efficiency, signal_efficiency_error = scan["veto_signal"].efficiency()
    background_acceptance, background_acceptance_error = scan["veto_background"].efficiency()
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = scan[
        "current_trigger_signal"
    ].efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = scan[
        "current_trigger_background"
    ].efficiency()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
        background_acceptance,
        signal_efficiency,
        xerr=background_acceptance_error,
        yerr=signal_efficiency_error,
        fmt="o-",
        color=colors["track"],
        linewidth=2,
        markersize=5,
        capsize=3,
        label="Veto BDT scan",
    )

    ax.errorbar(
        [current_trigger_background_acceptance[0]],
        [current_trigger_signal_efficiency[0]],
        xerr=[current_trigger_background_acceptance_error[0]],
        yerr=[current_trigger_signal_efficiency_error[0]],
        fmt="*",
        color=colors["l1"],
        markersize=15,
        capsize=3,
        zorder=6,
        label="Current trigger (GEV+CalRatio+track veto)",
    )

    plt.xlim(0, 0.001000)
    ax.set_xlabel("Background acceptance after preselection" if scan.get("preselection_trigger") else "Background acceptance")
    ax.set_ylabel("Fiducial signal event efficiency")
    ax.set_title("Veto BDT ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def build_report_figures(scan: dict, score_cuts: np.ndarray) -> dict[str, Figure]:
    figures = {"ROC (event-level, held-out test data)": build_roc_figure(scan, score_cuts)}
    import matplotlib.pyplot as plt

    for is_signal, quantity in [(True, "Fiducial signal efficiency"), (False, "Background acceptance")]:
        curves = [(dataset, counter) for dataset, (signal, _, counter) in scan["per_dataset"].items()
                  if signal == is_signal and counter.total_weight > 0]
        if curves:
            fig, ax = plt.subplots(figsize=(9, 5))
            for dataset, counter in curves:
                ax.step(score_cuts, counter.efficiency()[0], where="post",
                        label=parse_dataset(dataset, is_signal).tag)
            ax.set(xlabel="Minimum veto BDT score", ylabel=quantity, xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
            fig.tight_layout()
            figures[f"{quantity} by dataset"] = fig
    background_jet_pt = scan["background_jet_pt"]
    if any(np.any(sum_w_sq > 0) for _, _, sum_w_sq in background_jet_pt.values()):
        figures["weighted background leading truth jet_pt by dataset"] = build_prebinned_background_pt_figure(
            background_jet_pt, x_log=True, y_log=True, xlabel="leading truth jet_pt [GeV]"
        )
    return figures


def build_summary_rows(scan: dict) -> list[tuple[str, str]]:
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = scan[
        "current_trigger_signal"
    ].efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = scan[
        "current_trigger_background"
    ].efficiency()

    rows = [
        (
            "Current trigger background acceptance after preselection" if scan.get("preselection_trigger") else "Current trigger background acceptance",
            f"{current_trigger_background_acceptance[0]:.4%} +/- {current_trigger_background_acceptance_error[0]:.4%}",
        ),
        (
            "Current trigger signal efficiency",
            f"{current_trigger_signal_efficiency[0]:.4%} +/- {current_trigger_signal_efficiency_error[0]:.4%}",
        ),
    ]
    if scan.get("preselection_trigger") and scan["inclusive_background_yield"] > 0:
        full_acceptance = scan["current_trigger_background"].fired_weight[0] / scan["inclusive_background_yield"]
        rows.extend([
            ("Background preselection", f'{scan["preselection_trigger"]}, matched jet pT ≥ 30 GeV'),
            ("Background acceptance including preselection (scored datasets)", f"{100 * full_acceptance:.5g}%"),
        ])
        rows.extend((f"Preselection efficiency for {did}", f"{efficiency:.9g}")
                    for did, efficiency in scan["preselection_efficiencies"].items())
    window = "All eligible events" if scan["all_events"] else "Up to 10,000 eligible events per dataset"
    rows.append(("Held-out sample", window + ", excluding fetch-reserved training IDs by dataset, run and event."))
    fid = scan["fiducial"]
    seed = (f'a ≥30 GeV jet matched to {scan["preselection_trigger"]}'
            if scan["preselection_trigger"] else "no trigger preselection")
    rows.append(("Signal efficiency definition",
                 f"Among events with {seed} and at least one LLP with "
                 f"{fid['lxy_min']:g} < Lxy < {fid['lxy_max']:g} mm, "
                 f"pT > {fid['pt_min']:g} GeV and |η| < {fid['abs_eta_max']:g}, "
                 f"fraction with a passing jet within ΔR < {fid['matched_jet_delta_r']:g} of a fiducial LLP. "
                 "The aggregate gives equal weight to each contributing signal dataset."))
    return rows


def dataset_table(scan):
    index = scan["display_cut_index"]
    cut = scan["score_cuts"][index]
    headers = ("Dataset", "Measure", "Events", "Current trigger", f"BDT ≥ {cut:g}", "Files", "Status")
    records = []
    for dataset, status in scan["dataset_status"].items():
        signal = dataset in scan["signal_datasets"]
        n = scan["event_counts"].get(dataset, 0)
        base_value = bdt_value = "—"
        if dataset in scan["per_dataset"]:
            _, base, bdt = scan["per_dataset"][dataset]
            if base.total_weight > 0:
                base_value = f"{base.efficiency()[0][0]:.4%}"
                bdt_value = f"{bdt.efficiency()[0][index]:.4%}"
            else:
                status = "No positive fiducial weight" if signal else "No positive background weight"
        delivered, requested = scan["file_coverage"][dataset]
        coverage = f"{delivered}/{requested}" if requested is not None else str(delivered)
        records.append((dataset, "Signal efficiency" if signal else "Background acceptance",
                        f"{n:,}", base_value, bdt_value, coverage, status))
    return headers, records


def render_report(summary_rows, figures, report_path: Path, table=None):
    section = ""
    if table is not None:
        headers, records = table
        headings = "".join(f'<th scope="col">{html.escape(h)}</th>' for h in headers)
        rows = []
        for did, *values in records:
            tag = parse_dataset(did, values[0] == "Signal efficiency").tag
            name = (f'<details><summary>{html.escape(tag)}</summary>'
                    f'<span style="overflow-wrap:anywhere">{html.escape(did)}</span></details>')
            cells = "".join(f"<td>{html.escape(value)}</td>" for value in values)
            rows.append(f"<tr><td>{name}</td>{cells}</tr>")
        body = "".join(rows)
        section = (f'<section class="card"><h2>Per-dataset results</h2><table>'
                   f'<thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></section>')
    write_report(report_path, "results", "Veto BDT results report", summary_rows, figures, extra_section=section)
