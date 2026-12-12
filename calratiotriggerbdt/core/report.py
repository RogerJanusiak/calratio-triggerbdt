import base64
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - backend must be set before this import
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def figure_to_data_uri(fig: Figure, dpi: int = 100) -> str:
    """Embed a figure as PNG and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


LINEAR_X_MAX_PT = 200.0


def build_background_pt_figure(
    pt_by_tag: dict[str, tuple[np.ndarray, np.ndarray]], x_log: bool, y_log: bool, n_bins: int,
    xlabel: str = "jet_pt [GeV]",
) -> Figure:
    all_pt = np.concatenate([pt for pt, _weight in pt_by_tag.values()])
    if x_log:
        bins = np.logspace(np.log10(all_pt.min()), np.log10(all_pt.max()), n_bins)
    else:
        bins = np.linspace(0.0, LINEAR_X_MAX_PT, n_bins)

    histograms = {}
    for tag, (pt, weights) in pt_by_tag.items():
        sum_w = np.histogram(pt, bins=bins, weights=weights)[0]
        sum_w_sq = np.histogram(pt, bins=bins, weights=weights**2)[0]
        histograms[tag] = (bins, sum_w, sum_w_sq)
    return build_prebinned_background_pt_figure(histograms, x_log, y_log, xlabel)


def build_prebinned_background_pt_figure(
    hist_by_tag: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    x_log: bool, y_log: bool, xlabel: str = "jet_pt [GeV]",
) -> Figure:
    tags = sorted(hist_by_tag)
    edges = hist_by_tag[tags[0]][0]
    centers = 0.5 * (edges[:-1] + edges[1:])

    occupied = np.flatnonzero(sum(hist_by_tag[tag][1] for tag in tags) > 0)
    x_limits = (edges[occupied[0]], edges[occupied[-1] + 1]) if occupied.size else None
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(len(tags) - 1, 1)) for i in range(len(tags))]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bottom = np.zeros(len(centers))
    for tag, color in zip(tags, colors):
        counts = hist_by_tag[tag][1]
        ax.bar(edges[:-1], counts, width=np.diff(edges), bottom=bottom,
               align="edge", color=color, label=tag, linewidth=0)
        bottom = bottom + counts

    total_sum_w_sq = sum(hist_by_tag[tag][2] for tag in tags)
    ax.errorbar(
        centers, bottom, yerr=np.sqrt(total_sum_w_sq),
        fmt="none", ecolor="#edeff1", elinewidth=1, capsize=2,
    )
    if x_log:
        ax.set_xscale("log")
        if x_limits is not None:
            ax.set_xlim(*x_limits)
    else:
        ax.set_xlim(0.0, LINEAR_X_MAX_PT)
    if y_log:
        ax.set_yscale("log")
        positive = np.concatenate(
            [counts[counts > 0] for _edges, counts, _sq in hist_by_tag.values()]
            or [np.array([1.0])]
        )
        if positive.size:
            ax.set_ylim(positive.min() / 2.0, bottom.max() * 2.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Sigma$ mcEventWeight / bin")
    ax.set_title(f"x {'log' if x_log else 'linear'}, y {'log' if y_log else 'linear'}")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    return fig


HTML_STYLE = """
  :root {
    color-scheme: dark;
    --brand: #2468ae;
    --bg: #212529;
    --surface: #26292d;
    --surface-alt: #1b1e21;
    --raised: #292d32;
    --text: #edeff1;
    --muted: #c6ced6;
    --line: rgba(255, 255, 255, 0.09);
    --radius: 6px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, system-ui, "Segoe UI", Roboto, Helvetica, Arial,
                 sans-serif, "Apple Color Emoji", "Segoe UI Emoji";
    font-size: 16px;
    line-height: 1.5;
  }
  .navbar {
    background: var(--brand);
    color: #fff;
    padding: 0.85rem 1.5rem;
    font-weight: 600;
    font-size: 1.05rem;
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
  }
  .navbar .sub { font-weight: 400; font-size: 0.85rem; opacity: 0.85; }
  .hero {
    background: var(--surface);
    border-bottom: 1px solid var(--line);
    padding: 2rem 1.5rem;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  h1 { font-size: 1.9rem; font-weight: 600; margin: 0 0 0.4rem; }
  h2 { font-size: 1.2rem; font-weight: 600; margin: 0 0 1rem; }
  .meta {
    color: var(--muted);
    font-size: 0.9rem;
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
                 "Liberation Mono", monospace;
    word-break: break-all;
  }
  .picker { padding: 1.5rem 1.5rem 0; }
  .picker label { color: var(--muted); font-size: 0.9rem; margin-right: 0.5rem; }
  select {
    background: var(--surface-alt);
    color: var(--text);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: var(--radius);
    padding: 0.5rem 0.7rem;
    font-size: 0.95rem;
    max-width: 100%;
    min-width: 22rem;
  }
  select:focus { outline: 2px solid var(--brand); outline-offset: 1px; }
  main { padding: 1.5rem; }
  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
  }
  .badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    margin-left: 0.6rem;
    vertical-align: middle;
  }
  .badge--signal { background: rgba(221, 132, 82, 0.18); color: #dd8452; }
  .badge--background { background: rgba(76, 114, 176, 0.22); color: #7ea6dd; }
  table { border-collapse: collapse; width: 100%; max-width: 30rem; }
  td { padding: 0.4rem 0; border-bottom: 1px solid var(--line); font-size: 0.9rem; }
  td:first-child { color: var(--muted); }
  td:last-child {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
                 "Liberation Mono", monospace;
  }
  .warnings {
    margin-top: 1rem;
    padding: 0.75rem 1rem;
    background: rgba(240, 173, 78, 0.1);
    border-left: 3px solid #f0ad4e;
    border-radius: 0 var(--radius) var(--radius) 0;
    color: #f0ad4e;
    font-size: 0.88rem;
  }
  .empty { color: var(--muted); font-style: italic; }
  .plots { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
           gap: 1rem; }
  figure {
    margin: 0;
    background: var(--surface-alt);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow: hidden;
  }
  figure img { display: block; width: 100%; }
  figcaption {
    font-size: 0.78rem;
    color: var(--muted);
    padding: 0.5rem 0.75rem;
    border-top: 1px solid var(--line);
    background: var(--raised);
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas,
                 "Liberation Mono", monospace;
  }
  .panel { display: none; }
  .panel.active { display: block; }
"""


SAMPLE_PICKER_SCRIPT = """
  const select = document.getElementById("sample-select");
  function show(key) {
    document.querySelectorAll(".panel").forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "panel-" + key);
    });
  }
  select.addEventListener("change", function () { show(select.value); });
  show(select.value);
"""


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


def write_report(report_path: Path, command: str, title: str, summary_rows, figures, log_text=None, extra_section=""):
    plots_title = "Diagnostic plots" if log_text is not None else "Plots"
    log_section = ""
    if log_text is not None:
        log_section = (f'<section class="card"><h2>Training log</h2>'
                       f'<pre class="log">{html.escape(log_text)}</pre></section>')
    rows_html = "\n".join(
        f"      <tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>" for key, value in summary_rows
    )
    plots_html = "\n".join(
        f'      <figure><img src="{figure_to_data_uri(fig)}" alt="{html.escape(name)}">'
        f"<figcaption>{html.escape(name)}</figcaption></figure>"
        for name, fig in figures.items()
    )

    plots_section = f"""    <div class="card">
      <h2>{plots_title}</h2>
      <div class="plots">
{plots_html}
      </div>
    </div>""" if figures else ""

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{HTML_STYLE}{_REPORT_EXTRA_STYLE}</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">{html.escape(command)}</span></div>
<div class="hero">
  <div class="wrap">
    <h1>{html.escape(title)}</h1>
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
{extra_section}
{plots_section}
{log_section}
  </div>
</main>
</body>
</html>
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(document, encoding="utf-8")
