import json
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import xgboost as xgb

from calratiotriggerbdt.fetch.check import (
    build_histogram_figure,
    _background_leading_truth_pt_by_tag,
    derive_histogram_arrays,
    discover_dataset_stems,
    load_dataset,
    render_background_pt_figure,
    summarize_dataset,
    write_check_report,
)
from calratiotriggerbdt.core.config import DatasetInfo, FetchConfig
from calratiotriggerbdt.fetch.driver import write_chunk, write_fetch_metadata
from calratiotriggerbdt.fetch.processing import transform_to_training

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"

TAG_TO_DSID = {"JZ0": 801165, "JZ1": 801166, "JZ2": 801167, "JZ4": 801169}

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
            "truth_jet_pt": [[55.0], [65.0]],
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
        chunk = ak.with_field(chunk, [[3000.0], [3000.0]], "llp_Lxy")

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


# ---------------------------------------------------------- render_background_pt_figure


def make_background_rows(tags: list[str]) -> ak.Array:
    """One background row per tag, each its own event, with just the fields
    render_background_pt_figure needs."""
    n = len(tags)
    return ak.Array(
        {
            "signal": [0] * n,
            "is_signal": [0] * n,
            "leading_truth_jet_pt": [50.0 + i for i in range(n)],
            "mcEventWeight": [1.0] * n,
            "dsid": [TAG_TO_DSID[t] for t in tags],
            "event_idx": list(range(n)),  # one row per event, so nothing dedups away
            "tag": tags,
        }
    )


def test_render_background_pt_figure_stacks_every_dataset_into_one_figure():
    # JZ4 needs >1 distinct pt value - a single point gives degenerate
    # (zero-width) log-spaced bins, which matplotlib can't log-scale.
    rows = make_background_rows(["JZ0", "JZ1", "JZ2", "JZ4", "JZ4", "JZ4"])

    fig = render_background_pt_figure(rows, BACKGROUND_XSEC)

    assert fig is not None
    assert [text.get_text() for text in fig.axes[0].get_legend().get_texts()] == [
        "JZ0", "JZ1", "JZ2", "JZ4",
    ]


def test_render_background_pt_figure_none_without_background_rows():
    assert render_background_pt_figure(ak.Array([]), BACKGROUND_XSEC) is None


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

    assert document.count("data:image/png;base64,") == 14 + 1 + 2 * 14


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


# ------------------------------------------- leading truth jet background pt


def make_multi_jet_background_rows() -> ak.Array:
    """Two rows for one JZ4 event, a second JZ4 event, a JZ1 event, and one
    signal row."""
    return ak.Array(
        {
            "signal": [0, 0, 0, 0, 1],
            "is_signal": [0, 0, 0, 0, 1],
            "leading_truth_jet_pt": [120.0, 120.0, 300.0, 25.0, 999.0],
            "mcEventWeight": [3.0, 3.0, 2.0, 5.0, 1.0],
            "dsid": [801169, 801169, 801169, 801166, 801166],
            "event_idx": [7, 7, 8, 9, 9],
            "tag": ["JZ4", "JZ4", "JZ4", "JZ1", "JZ1"],
        }
    )


def test_dedups_to_one_entry_per_event_for_background_leading_truth_pt():
    pt_by_tag = _background_leading_truth_pt_by_tag(make_multi_jet_background_rows(), BACKGROUND_XSEC)

    jz4_pt, jz4_weight = pt_by_tag["JZ4"]
    assert sorted(zip(jz4_pt.tolist(), jz4_weight.tolist())) == [(120.0, 3.0), (300.0, 2.0)]
    assert pt_by_tag["JZ1"][0].tolist() == [25.0]  # the 999 GeV signal row is excluded




def test_background_leading_truth_pt_ignores_label_zero_rows_from_signal_datasets():
    # A jet near a non-fiducial LLP: signal==0 but from a signal dataset, so
    # it has no cross section and must not be treated as background.
    rows = make_multi_jet_background_rows()
    rows = ak.with_field(rows, [0, 0, 0, 0, 0], "signal")
    rows = ak.with_field(rows, [801169, 801169, 801169, 801166, 537567], "dsid")  # no xsec entry

    pt_by_tag = _background_leading_truth_pt_by_tag(rows, BACKGROUND_XSEC)

    assert sorted(pt_by_tag) == ["JZ1", "JZ4"]


def test_build_histogram_figure_skips_an_all_nan_series():
    # e.g. jet_width on HLT jets, which have no Width attribute.
    values = np.full(5, np.nan)

    figure = build_histogram_figure("jet_width", [("signal", values, np.ones(5), "red")])

    assert figure is not None


def test_build_histogram_figure_ignores_nan_entries_in_a_partly_finite_series():
    values = np.array([1.0, 2.0, np.nan, 3.0])

    figure = build_histogram_figure("jet_pt", [("signal", values, np.ones(4), "red")])

    assert figure is not None
