import html
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from calratiotriggerbdt.core.report import figure_to_data_uri, write_report
from calratiotriggerbdt.test.utils import colors
from calratiotriggerbdt.core.config import parse_dataset


def build_roc_figure(signal, background, current_signal, current_background, preselection, *, title="After preselection", x_window=0.001) -> Figure:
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
    ax.set_xlim(0, max(x_window, 1.1 * trigger_upper))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Background acceptance after preselection" if preselection else "Background acceptance")
    ax.set_ylabel("Fiducial signal event efficiency" if preselection else "Signal event efficiency")
    ax.set_title(f"{title} ROC (held-out data)")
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
            "Current trigger signal efficiency after preselection",
            f"{current_trigger_signal_efficiency[0]:.4%} +/- {current_trigger_signal_efficiency_error[0]:.4%}",
        ),
    ]
    if scan.get("preselection_trigger") and scan["inclusive_background_yield"] > 0:
        full_acceptance = scan["current_trigger_background"].fired_weight[0] / scan["inclusive_background_yield"]
        rows.extend([
            ("Background preselection", f'{scan["preselection_trigger"]}, matched jet pT ≥ 30 GeV'),
            ("Background acceptance including preselection (scored datasets)", f"{100 * full_acceptance:.5g}%"),
        ])
    full_signal, full_signal_error = scan["full_trigger"]["current_trigger_signal"].efficiency()
    rows.append(("Full-trigger signal efficiency", f"{full_signal[0]:.4%} +/- {full_signal_error[0]:.4%}"))
    window = "All eligible events" if scan["all_events"] else "Up to 10,000 eligible events per dataset"
    rows.append(("Held-out sample", window + ", excluding fetch-reserved training IDs by dataset, run and event."))
    fid = scan["fiducial"]
    seed = (f'a ≥30 GeV jet matched to {scan["preselection_trigger"]}'
            if scan["preselection_trigger"] else "no trigger preselection")
    rows.append(("Signal efficiency definition",
                 f"The full-trigger denominator includes all held-out signal events. The after-preselection "
                 f"denominator requires {seed} and at least one LLP with "
                 f"{fid['lxy_min']:g} < Lxy < {fid['lxy_max']:g} mm, "
                 f"pT > {fid['pt_min']:g} GeV and |η| < {fid['abs_eta_max']:g}. "
                 f"Both numerators count preselected events with a passing jet within ΔR < {fid['matched_jet_delta_r']:g} of a fiducial LLP. "
                 "The aggregate gives equal weight to each contributing signal dataset."))
    return rows


def render_report(scan, report_path: Path):
    options = []
    panels = []

    def plot(view, did, stage, background_override=None):
        signal, background = view["veto_signal"], view["veto_background"]
        current_signal, current_background = view["current_trigger_signal"], view["current_trigger_background"]
        if did is not None:
            is_signal, current, veto = view["per_dataset"][did]
            if is_signal:
                signal, current_signal = veto, current
            else:
                background, current_background = veto, current
        if background_override is not None:
            background, current_background = background_override
        if signal.total_weight <= 0 or background.total_weight <= 0:
            return f"<p>{stage} ROC requires positive signal and background totals.</p>"
        conditional = stage == "After preselection"
        window = 0.001
        if not conditional:
            selected = scan["veto_background"]
            if background_override is not None:
                selected = scan["background_without_jz1"][0]
            elif did is not None and did not in scan["signal_datasets"]:
                selected = scan["per_dataset"][did][2]
            if selected.total_weight > 0:
                window *= selected.total_weight / background.total_weight
        fig = build_roc_figure(signal, background, current_signal, current_background,
                               conditional, title=stage, x_window=window)
        return f'<figure><img src="{figure_to_data_uri(fig)}" alt="{stage} ROC"></figure>'

    def add_panel(label, description, did=None, *, available=True, without_jz1=False):
        key = len(options)
        options.append(f'<option value="{key}">{html.escape(label)}</option>')
        images = ""
        if without_jz1:
            full = scan["full_trigger"]
            images = (plot(full, None, "Full trigger", full["background_without_jz1"])
                      + plot(scan, None, "After preselection", scan["background_without_jz1"]))
        elif available:
            images = plot(scan["full_trigger"], did, "Full trigger") + plot(scan, did, "After preselection")
        hidden = "" if key == 0 else " hidden"
        panels.append(f'<div data-roc-panel="{key}"{hidden}><p>{html.escape(description)}</p>{images}</div>')

    add_panel("All datasets", "All contributing signal and background datasets.")
    if "background_without_jz1" in scan:
        add_panel("All datasets except JZ1",
                  "All contributing signals, with JZ1 excluded from background acceptance.", without_jz1=True)
    for did, status in scan["dataset_status"].items():
        is_signal = did in scan["signal_datasets"]
        kind = "signal" if is_signal else "background"
        tag = parse_dataset(did, is_signal).tag
        label = f"{tag if tag != 'unknown' else did} ({kind})"
        if did not in scan["per_dataset"]:
            add_panel(label, f"{did} — {status}.", available=False)
        else:
            description = (f"{did} against all contributing backgrounds." if is_signal
                           else f"All contributing signals against {did}.")
            add_panel(label, description, did)

    section = (f'<section class="card"><h2>Event-level ROC</h2>'
               f'<label for="roc-dataset">Dataset </label><select id="roc-dataset">{"".join(options)}</select>'
               f'{"".join(panels)}'
               """<script>
               (() => {
                 const section = document.currentScript.parentElement;
                 const select = section.querySelector("#roc-dataset");
                 function showDataset() {
                   section.querySelectorAll("[data-roc-panel]").forEach(panel => {
                     panel.hidden = panel.dataset.rocPanel !== select.value;
                   });
                 }
                 select.addEventListener("change", showDataset);
                 showDataset();
               })();
               </script></section>""")
    write_report(report_path, "results", "Veto BDT results report", build_summary_rows(scan), {}, extra_section=section)
