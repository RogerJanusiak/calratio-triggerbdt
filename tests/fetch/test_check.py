import json
from pathlib import Path

import awkward as ak
import pytest
import xgboost as xgb

from fetch.check import (
    _filtered_background_pt_by_tag,
    derive_histogram_arrays,
    discover_dataset_stems,
    load_dataset,
    render_background_pt_figures,
    render_leading_background_pt_figure,
    summarize_dataset,
    write_check_report,
)
from core.config import DatasetInfo, FetchConfig
from fetch.driver import write_chunk, write_fetch_metadata
from fetch.processing import transform_to_training

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"

TAG_TO_DSID = {"JZ0": 801165, "JZ1": 801166, "JZ2": 801167, "JZ4": 801169}

# cross_section_pb chosen so cross_section_pb * PB_TO_FB * filter_efficiency
# * k_factor / sum_of_weights == 1 - i.e. cross_section_weight reduces to
# raw mcEventWeight at luminosity_fb=1, so existing weight-based assertions
# don't need to change just because of xsec normalization.
BACKGROUND_XSEC = {
    dsid: {"cross_section_pb": 0.001, "filter_efficiency": 1.0, "k_factor": 1.0, "sum_of_weights": 1.0}
    for dsid in (*TAG_TO_DSID.values(), 999)  # 999: make_rows(is_signal=False)'s dsid
}


def load_tiny_track_model() -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(str(TINY_TRACK_MODEL_PATH))
    return model


def make_rows(is_signal: bool) -> ak.Array:
    """A small, real set of transform_to_training output rows for tests."""
    chunk = ak.Array(
        {
            "runNumber": [111, 112],
            "eventNumber": [222, 223],
            "mcEventWeight": [1.5, 2.0],
            "mu": [30.0, 32.0],
            "jet_pt": [[50.0, 5.0], [60.0]],
            "jet_eta": [[0.0, 0.0], [0.1]],
            "jet_phi": [[0.0, 0.0], [0.1]],
            "jet_timing": [[1.0, 1.0], [1.2]],
            "jet_width": [[0.05, 0.05], [0.06]],
            "jet_emf": [[0.05, 0.05], [0.04]],
            "track_pt": [[10.0], [12.0]],
            "track_eta": [[0.01], [0.02]],
            "track_phi": [[0.01], [0.02]],
            "track_d0": [[0.01], [0.02]],
            "track_qOverP": [[0.001], [0.001]],
            "track_z0": [[1.0], [1.1]],
            "track_vz": [[0.5], [0.5]],
            "track_pv_z": [[0.5], [0.5]],
            "track_theta": [[1.5], [1.5]],
        }
    )
    if is_signal:
        chunk = ak.with_field(chunk, [[40.0], [55.0]], "llp_pt")
        chunk = ak.with_field(chunk, [[0.0], [0.1]], "llp_eta")
        chunk = ak.with_field(chunk, [[0.0], [0.1]], "llp_phi")

    config = FetchConfig(
        jet_pt_min=30.0, calratio_log_ratio_cut=1.2, track_jet_delta_r=0.4, llp_jet_delta_r=0.4
    )
    info = DatasetInfo(
        dsid=999, is_signal=is_signal, tag="mH125_mS55_ct5320" if is_signal else "JZ2",
        mH=125 if is_signal else 0, mS=55 if is_signal else 0, ct=5320 if is_signal else 0,
    )
    return transform_to_training(chunk, load_tiny_track_model(), config, info)


def write_fixture_dataset(
    output_dir: Path, stem: str, rows: ak.Array, is_signal_dataset: bool = True, **meta_overrides
) -> None:
    output = str(output_dir / f"{stem}.parquet")
    write_chunk([rows], output, file_index=0)
    # dsid must match make_rows', so background_xsec lookup by dsid succeeds.
    info = DatasetInfo(dsid=999, is_signal=is_signal_dataset, tag=stem, mH=0, mS=0, ct=0)
    fields = dict(
        n_events=len(rows), n_jets=len(rows),
        sum_weight_total=3.0,
    )
    fields.update(meta_overrides)
    write_fetch_metadata(output, dataset=stem, info=info, **fields)


# -------------------------------------------------------------- discover_dataset_stems


def test_discover_dataset_stems_finds_chunked_datasets(tmp_path):
    (tmp_path / "sigA_000.parquet").write_text("")
    (tmp_path / "sigA_001.parquet").write_text("")
    (tmp_path / "bkgB_000.parquet").write_text("")
    (tmp_path / "sigA_n_events.json").write_text("{}")  # not a chunk, should be ignored
    (tmp_path / "notes.txt").write_text("")

    stems = discover_dataset_stems(tmp_path)

    assert stems == ["bkgB", "sigA"]


def test_discover_dataset_stems_empty_dir_returns_empty_list(tmp_path):
    assert discover_dataset_stems(tmp_path) == []


# --------------------------------------------------------------------- load_dataset


def test_load_dataset_concatenates_all_chunks_and_reads_sidecar(tmp_path):
    rows = make_rows(is_signal=True)
    write_fixture_dataset(tmp_path, "sigA", rows, n_events=99)

    loaded_rows, meta = load_dataset(tmp_path, "sigA")

    assert len(loaded_rows) == len(rows)
    assert meta["n_events"] == 99


def test_load_dataset_missing_dataset_returns_empty(tmp_path):
    rows, meta = load_dataset(tmp_path, "does_not_exist")

    assert len(rows) == 0
    assert meta == {}


# ----------------------------------------------------------------- summarize_dataset


def test_summarize_dataset_counts_signal_background_and_cuts():
    rows = make_rows(is_signal=True)  # all 3 jets are signal-labeled; jet1 fails GEV
    meta = {"n_events": 2, "n_jets": len(rows), "sum_weight_total": 1.0}

    summary = summarize_dataset("sigA", rows, meta)

    assert summary.n_jets == 3
    assert summary.n_signal_jets == 3
    assert summary.n_background_jets == 0
    assert summary.n_passes_gev == 2
    assert summary.n_passes_calratio == 3
    assert summary.n_passes_both == 2
    assert summary.warnings == []


def test_summarize_dataset_warns_on_zero_jets():
    summary = summarize_dataset("empty", ak.Array([]), {})

    assert summary.n_jets == 0
    assert "No jets written" in summary.warnings


def test_summarize_dataset_warns_on_sidecar_mismatch():
    rows = make_rows(is_signal=True)
    meta = {"n_jets": len(rows) + 1}

    summary = summarize_dataset("sigA", rows, meta)

    assert any("doesn't match sidecar" in w for w in summary.warnings)


# ------------------------------------------------------------ derive_histogram_arrays


def test_derive_histogram_arrays_includes_derived_n_nearby_tracks():
    rows = make_rows(is_signal=True)

    arrays, event_mask = derive_histogram_arrays(rows)

    assert set(arrays) == {
        "jet_pt", "jet_eta", "jet_phi", "jet_timing", "jet_width", "jet_emf",
        "mu", "n_nearby_tracks", "n_tracks", "min_track_score", "max_track_score",
        "mean_track_score", "min_track_dr",
    }
    assert arrays["n_nearby_tracks"].tolist() == [1, 1, 1]
    assert arrays["jet_pt"].tolist() == [50.0, 5.0, 60.0]
    # mu is event-level (2 events: [30.0, 32.0]), broadcast to 3 jet rows -
    # derive_histogram_arrays dedups it back down to one entry per event.
    assert arrays["mu"].tolist() == [30.0, 32.0]
    assert event_mask.tolist() == [True, False, True]


def test_derive_histogram_arrays_empty_rows_returns_empty_dict():
    arrays, event_mask = derive_histogram_arrays(ak.Array([]))
    assert arrays == {}
    assert event_mask.tolist() == []


# --------------------------------------------------------- render_background_pt_figures


def make_background_rows(tags: list[str]) -> ak.Array:
    """One background row per tag, just the fields render_background_pt_figures needs."""
    n = len(tags)
    return ak.Array(
        {
            "signal": [0] * n,
            "jet_pt": [50.0 + i for i in range(n)],
            "mcEventWeight": [1.0] * n,
            "dsid": [TAG_TO_DSID[t] for t in tags],
            "tag": tags,
        }
    )


def test_render_background_pt_figures_only_excl_jz0_1_2_variant_missing_when_only_low_jz():
    # Only JZ0-2 present: excluding JZ0 alone still leaves JZ1+JZ2, so that
    # variant is built; excluding JZ0-2 together leaves nothing, so only
    # that one is skipped rather than plotting an empty figure.
    rows = make_background_rows(["JZ0", "JZ1", "JZ2"])

    figures = render_background_pt_figures(rows, BACKGROUND_XSEC)

    assert set(figures) == {
        "x_linear_y_linear", "x_linear_y_log", "x_log_y_linear", "x_log_y_log",
        "x_log_y_log_excl_JZ0",
    }


def test_render_background_pt_figures_adds_both_excl_variants_when_higher_jz_present():
    # JZ4 needs >1 distinct pt value - a single point gives degenerate
    # (zero-width) log-spaced bins, which matplotlib can't log-scale.
    rows = make_background_rows(["JZ0", "JZ1", "JZ2", "JZ4", "JZ4", "JZ4"])

    figures = render_background_pt_figures(rows, BACKGROUND_XSEC)

    assert "x_log_y_log_excl_JZ0" in figures
    assert "x_log_y_log_excl_JZ0_JZ1_JZ2" in figures
    assert len(figures) == 6

    # The exclude-JZ0 variant should come before the exclude-JZ0-2 variant,
    # matching the "progressively more excluded" order they're built in.
    keys = list(figures)
    assert keys.index("x_log_y_log_excl_JZ0") < keys.index("x_log_y_log_excl_JZ0_JZ1_JZ2")


# ------------------------------------------------------------------ write_check_report


def test_write_check_report_writes_report_with_dataset_and_aggregate_sections(tmp_path):
    signal_rows = make_rows(is_signal=True)
    background_rows = make_rows(is_signal=False)
    write_fixture_dataset(tmp_path, "sig_mH125_mS55_ct5320", signal_rows, is_signal_dataset=True)
    write_fixture_dataset(tmp_path, "bkg_JZ2", background_rows, is_signal_dataset=False)

    report_path = tmp_path / "report.html"
    outcome = write_check_report(tmp_path, report_path, BACKGROUND_XSEC)

    assert outcome == (2, 0)  # 2 datasets, 0 warnings
    assert report_path.exists()

    document = report_path.read_text(encoding="utf-8")
    assert document.startswith("<!DOCTYPE html>")

    # One dropdown option and one panel per sample: "All datasets", the
    # CalRatio cut-region section, plus the two fixture datasets.
    assert document.count("<option ") == 4
    assert document.count('class="panel"') == 4
    assert '<option value="all">All datasets</option>' in document
    assert (
        '<option value="cut_region_calratio">CalRatio cut region (failed)</option>' in document
    )
    assert "sig_mH125_mS55_ct5320 (signal)" in document
    assert "bkg_JZ2 (background)" in document

    # Plots are inlined as data URIs, so the report is a single self-contained
    # file: 13 HISTOGRAM_FIELDS + 1 extra log-y jet_pt variant = 14 figures per
    # panel using build_histogram_figure, plus 5 stacked-by-JZ background-pt
    # variants on the "All datasets" panel only - the 4 axis-scale variants
    # plus the excl-JZ0 variant (this fixture's only background tag is JZ2,
    # so excluding JZ0 alone still leaves something to plot, but excluding
    # JZ0-2 together leaves nothing, so that 6th variant is skipped), plus 1
    # leading-jet background-pt figure. The CalRatio cut-region panel
    # contributes 0: make_rows' jet_emf (0.04-0.05) passes the cut for every
    # fixture jet, so nothing fails it and that panel renders its "no plots"
    # placeholder instead.
    assert document.count("data:image/png;base64,") == 14 + 5 + 1 + 2 * 14


def test_write_check_report_returns_none_when_no_datasets_found(tmp_path):
    outcome = write_check_report(tmp_path, tmp_path / "report.html", BACKGROUND_XSEC)

    assert outcome is None
    assert not (tmp_path / "report.html").exists()


def test_write_check_report_reports_warnings_found(tmp_path):
    write_fixture_dataset(tmp_path, "bkg_JZ2", make_rows(is_signal=False), is_signal_dataset=False)
    write_fixture_dataset(
        tmp_path, "sig_mH125_mS55_ct5320", make_rows(is_signal=True),
        is_signal_dataset=True, n_jets=999,  # mismatches the real row count -> a warning
    )

    n_datasets, n_warnings = write_check_report(tmp_path, tmp_path / "report.html", BACKGROUND_XSEC)

    assert n_datasets == 2
    assert n_warnings == 1


# --------------------------------------------------- leading-jet background pt


def make_multi_jet_background_rows() -> ak.Array:
    """Two JZ4 events sharing an eventNumber but differing in runNumber, plus one JZ1 event."""
    return ak.Array(
        {
            "signal": [0, 0, 0, 0, 0, 1],
            "jet_pt": [40.0, 300.0, 120.0, 90.0, 25.0, 999.0],
            "mcEventWeight": [2.0, 2.0, 3.0, 3.0, 5.0, 1.0],
            "dsid": [801169, 801169, 801169, 801169, 801166, 801166],
            "runNumber": [1, 1, 2, 2, 1, 1],
            "eventNumber": [7, 7, 7, 7, 8, 8],
            "tag": ["JZ4", "JZ4", "JZ4", "JZ4", "JZ1", "JZ1"],
        }
    )


def test_leading_only_keeps_one_highest_pt_background_jet_per_event():
    pt_by_tag = _filtered_background_pt_by_tag(make_multi_jet_background_rows(), BACKGROUND_XSEC, leading_only=True)

    jz4_pt, jz4_weight = pt_by_tag["JZ4"]
    assert sorted(zip(jz4_pt.tolist(), jz4_weight.tolist())) == [(120.0, 3.0), (300.0, 2.0)]
    assert pt_by_tag["JZ1"][0].tolist() == [25.0]  # the 999 GeV signal jet is ignored


def test_render_leading_background_pt_figure_labels_leading_jet_axis():
    fig = render_leading_background_pt_figure(make_multi_jet_background_rows(), BACKGROUND_XSEC)

    assert fig.axes[0].get_xlabel() == "leading jet_pt [GeV]"


def test_render_leading_background_pt_figure_none_without_background():
    rows = make_multi_jet_background_rows()
    assert render_leading_background_pt_figure(rows[ak.to_numpy(rows["signal"]) == 1], BACKGROUND_XSEC) is None
