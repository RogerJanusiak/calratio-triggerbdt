import html
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from core.report import HTML_STYLE, build_background_pt_figure, figure_to_data_uri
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
    ax.set_xlabel("Background acceptance")
    ax.set_ylabel("Signal efficiency")
    ax.set_title("Veto BDT ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


LOW_JZ_TAGS = {"JZ0", "JZ1", "JZ2"}  # dominate the weighted spectrum by orders of magnitude - see build_report_figures


def build_report_figures(scan: dict, score_cuts: np.ndarray) -> dict[str, Figure]:
    figures = {"ROC (event-level, held-out test data)": build_roc_figure(scan, score_cuts)}
    background_jet_pt = scan["background_jet_pt"]
    if background_jet_pt:
        figures["weighted background jet_pt by dataset"] = build_background_pt_figure(
            background_jet_pt, x_log=True, y_log=True, n_bins=100
        )
        # JZ0-JZ2's cross-section is orders of magnitude larger than JZ3+'s, so they swamp
        # the plot above into invisibility for every higher slice - drop them to see JZ3+.
        jz3_plus = {tag: v for tag, v in background_jet_pt.items() if tag not in LOW_JZ_TAGS}
        if jz3_plus:
            figures["weighted background jet_pt by dataset (JZ3+ only)"] = build_background_pt_figure(
                jz3_plus, x_log=True, y_log=True, n_bins=100
            )
    return figures


def build_summary_rows(scan: dict) -> list[tuple[str, str]]:
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = scan[
        "current_trigger_signal"
    ].efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = scan[
        "current_trigger_background"
    ].efficiency()

    return [
        (
            "Current trigger background acceptance",
            f"{current_trigger_background_acceptance[0]:.4%} +/- {current_trigger_background_acceptance_error[0]:.4%}",
        ),
        (
            "Current trigger signal efficiency",
            f"{current_trigger_signal_efficiency[0]:.4%} +/- {current_trigger_signal_efficiency_error[0]:.4%}",
        ),
    ]


def render_report(summary_rows: list[tuple[str, str]], figures: dict[str, Figure], report_path: Path) -> None:
    rows_html = "\n".join(
        f"      <tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>" for key, value in summary_rows
    )
    plots_html = "\n".join(
        f'      <figure><img src="{figure_to_data_uri(fig)}" alt="{html.escape(name)}">'
        f"<figcaption>{html.escape(name)}</figcaption></figure>"
        for name, fig in figures.items()
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Veto BDT results report</title>
<style>{HTML_STYLE}</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">results</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Veto BDT results report</h1>
  </div>
</div>
<main>
  <div class="wrap">
    <section class="card">
      <h2>Summary</h2>
      <table>
{rows_html}
      </table>
    </section>
    <div class="card">
      <h2>Plots</h2>
      <div class="plots">
{plots_html}
      </div>
    </div>
  </div>
</main>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(document, encoding="utf-8")
