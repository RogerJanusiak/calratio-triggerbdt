from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from core.report import build_prebinned_background_pt_figure, write_report
from results.utils import colors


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
    ax.set_ylabel("Signal efficiency")
    ax.set_title("Veto BDT ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def build_report_figures(scan: dict, score_cuts: np.ndarray) -> dict[str, Figure]:
    figures = {"ROC (event-level, held-out test data)": build_roc_figure(scan, score_cuts)}
    background_jet_pt = scan["background_jet_pt"]
    if background_jet_pt:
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
            ("Background acceptance including preselection (scored datasets)", f"{full_acceptance:.4%}"),
        ])
        rows.extend((f"Preselection efficiency for {did}", f"{efficiency:.9g}")
                    for did, efficiency in scan["preselection_efficiencies"].items())
    return rows


def render_report(summary_rows: list[tuple[str, str]], figures: dict[str, Figure], report_path: Path) -> None:
    write_report(report_path, "results", "Veto BDT results report", summary_rows, figures)
