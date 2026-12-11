import html
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from calratiobdt.core.report import SAMPLE_PICKER_SCRIPT, figure_to_data_uri, write_report
from calratiobdt.results.utils import colors
from calratiobdt.core.config import parse_dataset


def build_roc_figure(signal, background, current_signal, current_background, preselection) -> Figure:
    import matplotlib.pyplot as plt

    signal_efficiency, signal_efficiency_error = signal.efficiency()
    background_acceptance, background_acceptance_error = background.efficiency()
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = current_signal.efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = current_background.efficiency()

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

    trigger_upper = current_trigger_background_acceptance[0] + current_trigger_background_acceptance_error[0]
    ax.set_xlim(0, max(0.001, 1.1 * trigger_upper))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Background acceptance after preselection" if preselection else "Background acceptance")
    ax.set_ylabel("Fiducial signal event efficiency")
    ax.set_title("Veto BDT ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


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


def render_report(scan, report_path: Path):
    options = []
    panels = []

    def add_panel(label, description, signal, background, current_signal, current_background):
        key = len(options)
        options.append(f'<option value="{key}">{html.escape(label)}</option>')
        image = ""
        if signal is not None and background is not None:
            if signal.total_weight > 0 and background.total_weight > 0:
                fig = build_roc_figure(signal, background, current_signal, current_background,
                                       scan["preselection_trigger"])
                image = f'<figure><img src="{figure_to_data_uri(fig)}" alt="ROC for {html.escape(label)}"></figure>'
            else:
                description += " The ROC requires positive signal and background totals."
        active = " active" if key == 0 else ""
        panels.append(f'<div class="panel{active}" id="panel-{key}"><p>{html.escape(description)}</p>{image}</div>')

    signal, background = scan["veto_signal"], scan["veto_background"]
    current_signal, current_background = scan["current_trigger_signal"], scan["current_trigger_background"]
    add_panel("All datasets", "All contributing signal and background datasets.",
              signal, background, current_signal, current_background)
    for did, status in scan["dataset_status"].items():
        is_signal = did in scan["signal_datasets"]
        kind = "signal" if is_signal else "background"
        tag = parse_dataset(did, is_signal).tag
        label = f"{tag if tag != 'unknown' else did} ({kind})"
        if did not in scan["per_dataset"]:
            add_panel(label, f"{did} — {status}.", None, None, None, None)
            continue
        _, current, veto = scan["per_dataset"][did]
        if is_signal:
            add_panel(label, f"{did} against the combined background.",
                      veto, background, current, current_background)
        else:
            add_panel(label, f"Combined signal against {did}.",
                      signal, veto, current_signal, current)

    section = (f'<section class="card"><h2>Event-level ROC</h2>'
               f'<label for="sample-select">Dataset </label><select id="sample-select">{"".join(options)}</select>'
               f'{"".join(panels)}</section><script>{SAMPLE_PICKER_SCRIPT}</script>')
    write_report(report_path, "results", "Veto BDT results report", build_summary_rows(scan), {}, extra_section=section)
