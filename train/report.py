"""
Diagnostic figures and the self-contained HTML report for `rjbdt train`.

Mirrors fetch/check.py's approach: every plot is built as an in-memory
matplotlib Figure and inlined into one HTML file as a base64 PNG (see
fetch.check.figure_to_data_uri), so the report has no sidecar image
directory and can be copied or shared on its own.

Four plots, the standard set for judging whether a training run converged
sensibly rather than overfitting or learning nothing:

- eval-metric curve (train vs val per boosting round) - convergence/overfitting
- score distribution, split by signal/background and train/val - the
  classic overtraining check (a class's train and val histograms visibly
  diverging means the model memorized training rows rather than learning a
  generalizable boundary)
- ROC-style curve (signal efficiency vs background acceptance on the held-out
  val split) - discrimination power, the plain-ML analogue of the
  trigger-emulation scan in calratioemulation's test_veto_bdt.ipynb, computed
  directly from val scores rather than needing that notebook's event-level
  trigger machinery
- feature importance - sanity check on what the model actually learned
"""

import html
from pathlib import Path

import numpy as np
import xgboost as xgb
from matplotlib.figure import Figure

from core.report import HTML_STYLE, figure_to_data_uri

SIGNAL_COLOR = "#DD8452"
BACKGROUND_COLOR = "#4C72B0"


def build_auc_curve_figure(evals_result: dict, metric: str) -> Figure:
    """Train vs val eval-metric per boosting round."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(evals_result["train"][metric], label="train")
    ax.plot(evals_result["val"][metric], label="val")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(metric)
    ax.legend()
    fig.tight_layout()
    return fig


def build_score_distribution_figure(
    y_train: np.ndarray,
    train_scores: np.ndarray,
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> Figure:
    """
    Model score, split by signal/background (color) and train/val (filled
    vs. outline) - the classic overtraining check: if a class's train and
    val histograms visibly diverge, the model has memorized training rows
    rather than learned a generalizable decision boundary.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    bins = np.linspace(0.0, 1.0, 51)
    series = [
        ("train signal", train_scores[y_train == 1], SIGNAL_COLOR, True),
        ("train background", train_scores[y_train == 0], BACKGROUND_COLOR, True),
        ("val signal", val_scores[y_val == 1], SIGNAL_COLOR, False),
        ("val background", val_scores[y_val == 0], BACKGROUND_COLOR, False),
    ]
    for label, values, color, filled in series:
        if len(values) == 0:
            continue
        if filled:
            ax.hist(values, bins=bins, density=True, alpha=0.35, color=color, label=label)
        else:
            ax.hist(
                values, bins=bins, density=True, histtype="step",
                linewidth=1.8, color=color, label=label,
            )
    ax.set_yscale("log")
    ax.set_xlabel("model score")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def weighted_roc_curve(
    y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Weighted signal-efficiency vs. background-acceptance curve, scanning
    every observed score as a threshold.

    Returns (background_acceptance, signal_efficiency, auc), both curve
    arrays starting from a prepended (0,0) origin. `auc` is the trapezoidal
    area under that curve. The curves reach (1,1) naturally once every row
    of a class has been included - not forced, since a class with zero
    total weight (e.g. no signal in this split at all) should stay at 0
    throughout rather than being reported as if it reached 100%.
    """
    is_signal = y_true.astype(bool)
    order = np.argsort(-scores, kind="stable")  # highest (most signal-like) score first
    sorted_is_signal = is_signal[order]
    sorted_weights = weights[order]

    total_signal_weight = sorted_weights[sorted_is_signal].sum()
    total_background_weight = sorted_weights[~sorted_is_signal].sum()

    cum_signal = np.cumsum(np.where(sorted_is_signal, sorted_weights, 0.0))
    cum_background = np.cumsum(np.where(~sorted_is_signal, sorted_weights, 0.0))

    signal_efficiency = (
        cum_signal / total_signal_weight if total_signal_weight > 0 else np.zeros_like(cum_signal)
    )
    background_acceptance = (
        cum_background / total_background_weight
        if total_background_weight > 0
        else np.zeros_like(cum_background)
    )

    background_acceptance = np.concatenate([[0.0], background_acceptance])
    signal_efficiency = np.concatenate([[0.0], signal_efficiency])

    auc = float(np.trapezoid(signal_efficiency, background_acceptance))
    return background_acceptance, signal_efficiency, auc


def build_roc_figure(
    background_acceptance: np.ndarray, signal_efficiency: np.ndarray, auc: float
) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(
        background_acceptance, signal_efficiency, color=SIGNAL_COLOR,
        linewidth=2, label=f"val (AUC={auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, label="random")
    ax.set_xlabel("background acceptance")
    ax.set_ylabel("signal efficiency")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def build_feature_importance_figure(model: xgb.Booster) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    xgb.plot_importance(model, ax=ax)
    fig.tight_layout()
    return fig


_REPORT_EXTRA_STYLE = """
  pre.log {
    background: var(--surface-alt);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    max-height: 32rem;
    overflow: auto;
    font-size: 0.82rem;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
                 "Liberation Mono", monospace;
  }
"""


def render_training_report(
    log_text: str,
    summary_rows: list[tuple[str, str]],
    figures: dict[str, Figure],
    report_path: Path,
) -> None:
    """Write the self-contained training report: a summary table, the
    diagnostic plots, then the full captured training log."""
    rows_html = "\n".join(
        f"      <tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>"
        for key, value in summary_rows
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
<title>Training report</title>
<style>{HTML_STYLE}{_REPORT_EXTRA_STYLE}</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">train</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Training report</h1>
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
      <h2>Diagnostic plots</h2>
      <div class="plots">
{plots_html}
      </div>
    </div>
    <section class="card">
      <h2>Training log</h2>
      <pre class="log">{html.escape(log_text)}</pre>
    </section>
  </div>
</main>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(document, encoding="utf-8")
