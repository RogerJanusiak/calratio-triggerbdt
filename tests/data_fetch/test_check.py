import json
from pathlib import Path

import awkward as ak
import xgboost as xgb
from typer.testing import CliRunner

from data_fetch.check import (
    app,
    derive_histogram_arrays,
    discover_dataset_stems,
    load_dataset,
    summarize_dataset,
)
from data_fetch.config import DatasetInfo, FetchConfig
from data_fetch.driver import write_chunk, write_fetch_metadata
from data_fetch.processing import transform_to_training

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"

runner = CliRunner()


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
    info = DatasetInfo(dsid=1, is_signal=is_signal_dataset, tag=stem, mH=0, mS=0, ct=0)
    fields = dict(
        n_events=len(rows), n_jets=len(rows),
        sum_weight_train=1.0, sum_weight_val=2.0, sum_weight_total=3.0,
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
    meta = {"n_events": 2, "n_jets": len(rows), "sum_weight_train": 1.0}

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

    arrays = derive_histogram_arrays(rows)

    assert set(arrays) == {
        "jet_pt", "jet_eta", "jet_phi", "jet_timing", "jet_width", "jet_emf",
        "mu", "n_nearby_tracks",
    }
    assert arrays["n_nearby_tracks"].tolist() == [1, 1, 1]
    assert arrays["jet_pt"].tolist() == [50.0, 5.0, 60.0]


def test_derive_histogram_arrays_empty_rows_returns_empty_dict():
    assert derive_histogram_arrays(ak.Array([])) == {}


# ------------------------------------------------------------------------- check CLI


def count_pdf_pages(path: Path) -> int:
    """Count page objects in a PDF without a PDF-parsing dependency.

    "/Type /Page" also matches as a substring of "/Type /Pages" (the one
    page-tree root object every PDF has), so subtract that count back out.
    """
    data = path.read_bytes()
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")


def test_check_writes_report_with_dataset_and_aggregate_sections(tmp_path):
    signal_rows = make_rows(is_signal=True)
    background_rows = make_rows(is_signal=False)
    write_fixture_dataset(tmp_path, "sig_mH125_mS55_ct5320", signal_rows, is_signal_dataset=True)
    write_fixture_dataset(tmp_path, "bkg_JZ2", background_rows, is_signal_dataset=False)

    report_path = tmp_path / "report.pdf"
    result = runner.invoke(app, [str(tmp_path), "--report", str(report_path)])

    assert result.exit_code == 0, result.output
    assert report_path.exists()
    assert report_path.read_bytes().startswith(b"%PDF")

    # 1 title page + 8 pooled signal-vs-background fields + 4 background-pt
    # axis-scale variants + 1 "All datasets" table + 2 datasets * (1 table
    # page + 8 histogram fields) = 1 + 8 + 4 + 1 + 2 * 9 = 32.
    assert count_pdf_pages(report_path) == 32


def test_check_exits_nonzero_when_no_datasets_found(tmp_path):
    result = runner.invoke(app, [str(tmp_path)])

    assert result.exit_code != 0
