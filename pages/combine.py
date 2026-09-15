"""Combines rjbdt's three generated HTML reports (fetch, train, results)
into a single self-contained HTML file: one shared navbar/header, then each
report's own content stacked as its own section with a short "what this
page shows" blurb prepended.

Meant to be committed to the repo (as the one file `public/index.html` by
default) and published via GitLab Pages - this module only writes files, it
never touches git itself.
"""

import html
from pathlib import Path
from typing import NamedTuple, Optional


class ReportPage(NamedTuple):
    key: str  # section anchor id, e.g. "fetch"
    title: str  # section heading, e.g. "Fetch report"
    description: str  # the read-me blurb shown at the top of the section


PAGES: list[ReportPage] = [
    ReportPage(
        key="fetch",
        title="Fetch report",
        description=(
            "Validates rjbdt fetch's output: per-dataset event/jet counts, the signal/background "
            "split, GEV and CalRatio trigger pass rates, and any sanity-check warnings, plus an "
            "aggregate view pooling every dataset fetched so far."
        ),
    ),
    ReportPage(
        key="train",
        title="Training report",
        description=(
            "Summarizes one rjbdt train run: the eval-metric curve across boosting rounds, an "
            "overtraining check (train vs held-out score distributions), a weighted ROC curve, "
            "XGBoost's feature importances, and the full training log."
        ),
    ),
    ReportPage(
        key="results",
        title="Results report",
        description=(
            "Scores the trained veto BDT and the current CalRatio trigger on held-out data: the "
            "event-level ROC comparing signal efficiency vs background acceptance, and the weighted "
            "leading truth jet_pt spectrum by JZ slice used to sanity-check the cross-section weighting."
        ),
    ),
]

# Every report built from core/report.py's HTML_STYLE shares this exact
# opening - see fetch/check.py, train/report.py, results/report.py. One
# string splice at this anchor is all _inject_blurb needs, no HTML parser.
_MAIN_WRAP_ANCHOR = '<main>\n  <div class="wrap">'


def _blurb_card(description: str) -> str:
    return f'    <div class="card">\n      <h2>About this page</h2>\n      <p>{html.escape(description)}</p>\n    </div>\n'


def _inject_blurb(document: str, description: str) -> str:
    """Insert a short "what this page shows" card right after <main>'s
    opening wrap div. Raises ValueError if the anchor isn't found."""
    if _MAIN_WRAP_ANCHOR not in document:
        raise ValueError(
            "Expected '<main>\\n  <div class=\"wrap\">' in the report HTML - "
            "has the shared template in core/report.py changed?"
        )
    return document.replace(_MAIN_WRAP_ANCHOR, _MAIN_WRAP_ANCHOR + "\n" + _blurb_card(description), 1)


def _extract_section(document: str) -> str:
    """Pull one report's <body> inner content out, dropping its own navbar
    div (the combined page uses a single shared one)."""
    body = document.split("<body>", 1)[1].split("</body>", 1)[0]
    navbar_start = body.find('<div class="navbar">')
    if navbar_start != -1:
        navbar_end = body.find("</div>", navbar_start) + len("</div>")
        body = body[:navbar_start] + body[navbar_end:]
    return body.strip()


def _combined_html(sections: list[tuple[ReportPage, str]]) -> str:
    from core.report import HTML_STYLE

    nav_links = " &middot; ".join(f'<a href="#{page.key}">{html.escape(page.title)}</a>' for page, _body in sections)
    sections_html = "\n".join(
        f'<section id="{page.key}">\n{body}\n</section>' for page, body in sections
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CalRatio BDT reports</title>
<style>{HTML_STYLE}
  section + section {{ border-top: 1px solid var(--line); }}
</style>
</head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">reports</span></div>
<div class="hero">
  <div class="wrap">
    <h1>CalRatio BDT reports</h1>
    <div class="meta">{nav_links}</div>
  </div>
</div>
{sections_html}
</body>
</html>
"""


def combine_reports(
    fetch_report: Optional[Path],
    train_report: Optional[Path],
    results_report: Optional[Path],
    output_path: Path,
) -> list[str]:
    """Read whichever of the three reports exist, inject a short read-me
    blurb into each, and write them all as sections of one combined HTML
    file at `output_path`. Returns the list of report keys included."""
    inputs = {"fetch": fetch_report, "train": train_report, "results": results_report}

    sections: list[tuple[ReportPage, str]] = []
    for page in PAGES:
        path = inputs[page.key]
        if path is None or not path.exists():
            continue
        document = path.read_text(encoding="utf-8")
        document = _inject_blurb(document, page.description)
        sections.append((page, _extract_section(document)))

    if not sections:
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_combined_html(sections), encoding="utf-8")
    return [page.key for page, _body in sections]
