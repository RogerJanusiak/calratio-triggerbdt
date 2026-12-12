import html as html_module

import pytest

from calratiotriggerbdt.pages.combine import PAGES, _inject_blurb, combine_reports

_FAKE_REPORT = """<!DOCTYPE html>
<html>
<head><title>Fake report</title></head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">fake</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Fake report</h1>
  </div>
</div>
<main>
  <div class="wrap">
    <p>real content</p>
  </div>
</main>
</body>
</html>
"""


def test_inject_blurb_adds_a_card_right_after_the_wrap_div():
    result = _inject_blurb(_FAKE_REPORT, "some description")

    assert "About this page" in result
    assert "some description" in result
    assert "real content" in result
    # the blurb card comes before the original content, not after
    assert result.index("some description") < result.index("real content")


def test_inject_blurb_escapes_html_in_the_description():
    result = _inject_blurb(_FAKE_REPORT, "<script>alert(1)</script>")

    assert "<script>alert(1)</script>" not in result
    assert "&lt;script&gt;" in result


def test_inject_blurb_raises_when_template_anchor_is_missing():
    with pytest.raises(ValueError, match="has the shared template"):
        _inject_blurb("<html><body>no main here</body></html>", "desc")


def test_combine_reports_writes_one_file_with_all_three_sections(tmp_path):
    fetch = tmp_path / "fetch_report.html"
    train = tmp_path / "train_report.html"
    results = tmp_path / "results_report.html"
    for path in (fetch, train, results):
        path.write_text(_FAKE_REPORT, encoding="utf-8")

    output = tmp_path / "public" / "index.html"
    written = combine_reports(fetch, train, results, output)

    assert set(written) == {"fetch", "train", "results"}
    assert output.exists()
    combined = output.read_text(encoding="utf-8")
    for page in PAGES:
        assert f'id="{page.key}"' in combined
        assert page.title in combined
        assert html_module.escape(page.description) in combined
    # only one shared navbar, not one per section
    assert combined.count('<div class="navbar">') == 1
    assert combined.count("real content") == 3


def test_combine_reports_skips_missing_inputs_without_erroring(tmp_path):
    fetch = tmp_path / "fetch_report.html"
    fetch.write_text(_FAKE_REPORT, encoding="utf-8")
    missing_train = tmp_path / "does_not_exist.html"

    output = tmp_path / "public" / "index.html"
    written = combine_reports(fetch, missing_train, None, output)

    assert written == ["fetch"]
    combined = output.read_text(encoding="utf-8")
    assert 'id="fetch"' in combined
    assert 'id="train"' not in combined
    assert 'id="results"' not in combined


def test_combine_reports_writes_nothing_when_no_inputs_found(tmp_path):
    output = tmp_path / "public" / "index.html"
    written = combine_reports(None, None, None, output)

    assert written == []
    assert not output.exists()
