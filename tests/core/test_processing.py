from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import vector
import xgboost as xgb

from core.config import FetchConfig
from core.processing import (
    build_jets,
    build_tracks,
    iter_chunks,
    leading_truth_jet_pt,
    match_tracks_to_jets,
    score_tracks,
    summarize_nearby_tracks,
)

TINY_TRACK_MODEL_PATH = Path(__file__).parent.parent / "fetch" / "fixtures" / "tiny_track_model.json"


def load_tiny_track_model() -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(str(TINY_TRACK_MODEL_PATH))
    return model


# ------------------------------------------------------------ leading_truth_jet_pt


def test_leading_truth_jet_pt_takes_the_max_per_event():
    chunk = ak.Array({"truth_jet_pt": [[10.0, 45.0, 20.0], [5.0]]})

    assert leading_truth_jet_pt(chunk).tolist() == [45.0, 5.0]


def test_leading_truth_jet_pt_is_nan_for_an_event_with_no_truth_jets():
    chunk = ak.Array({"truth_jet_pt": [[], [30.0]]})

    result = leading_truth_jet_pt(chunk)

    assert np.isnan(result[0])
    assert result[1] == 30.0


# ------------------------------------------------------------------- score_tracks


def test_score_tracks_returns_jagged_scores_matching_track_counts():
    model = load_tiny_track_model()
    chunk = ak.Array(
        {
            "track_pt": [[10.0, 20.0], []],
            "track_eta": [[0.1, 0.2], []],
            "track_phi": [[0.1, 0.2], []],
            "track_d0": [[0.01, 0.02], []],
            "track_qOverP": [[0.001, -0.001], []],
            "track_z0": [[1.0, 2.0], []],
            "track_vz": [[0.5, 0.5], []],
            "track_pv_z": [[0.5, 0.5], []],
            "track_theta": [[1.5, 1.6], []],
        }
    )

    scores = score_tracks(chunk, model)

    assert ak.num(scores, axis=1).tolist() == [2, 0]


def test_score_tracks_handles_no_tracks_anywhere_in_chunk():
    model = load_tiny_track_model()
    chunk = ak.Array(
        {
            "track_pt": [[], []],
            "track_eta": [[], []],
            "track_phi": [[], []],
            "track_d0": [[], []],
            "track_qOverP": [[], []],
            "track_z0": [[], []],
            "track_vz": [[], []],
            "track_pv_z": [[], []],
            "track_theta": [[], []],
        }
    )

    scores = score_tracks(chunk, model)

    assert scores.tolist() == [[], []]


# --------------------------------------------------------------------- build_jets


def test_build_jets_carries_extra_fields_alongside_kinematics():
    chunk = ak.Array(
        {
            "jet_pt": [[10.0, 20.0]],
            "jet_eta": [[0.1, 0.2]],
            "jet_phi": [[0.3, 0.4]],
            "jet_timing": [[1.0, 2.0]],
            "jet_width": [[0.05, 0.06]],
            "jet_emf": [[0.9, 0.8]],
        }
    )

    jets = build_jets(chunk)

    assert jets.pt.tolist() == [[10.0, 20.0]]
    assert jets.timing.tolist() == [[1.0, 2.0]]
    assert jets.width.tolist() == [[0.05, 0.06]]
    assert jets.emf.tolist() == [[0.9, 0.8]]


# ------------------------------------------------------------------- build_tracks


def test_build_tracks_stores_theta_as_raw_theta():
    chunk = ak.Array(
        {
            "track_pt": [[10.0]],
            "track_eta": [[0.1]],
            "track_phi": [[0.2]],
            "track_d0": [[0.01]],
            "track_qOverP": [[0.001]],
            "track_z0": [[1.0]],
            "track_vz": [[0.5]],
            "track_pv_z": [[0.5]],
            "track_theta": [[1.9]],
        }
    )
    track_scores = ak.Array([[0.7]])

    tracks = build_tracks(chunk, track_scores)

    assert "theta" not in tracks.fields
    assert tracks.raw_theta.tolist() == [[1.9]]
    assert tracks.d0.tolist() == [[0.01]]
    assert tracks.qOverP.tolist() == [[0.001]]
    assert tracks.delta_z0.tolist() == [[1.0]]  # z0 + vz - pv_z = 1.0 + 0.5 - 0.5
    assert tracks.score.tolist() == [[0.7]]
    # eta stays as-is: theta never collided with vector's coordinate resolution
    assert tracks.eta.tolist() == [[0.1]]


# -------------------------------------------------------------- match_tracks_to_jets


def test_match_tracks_to_jets_keeps_only_nearby_tracks_per_jet():
    # event with 2 jets, 2 tracks: track0 near jet0 only, track1 near neither
    jets = vector.zip(
        {"pt": ak.Array([[10.0, 20.0]]), "eta": ak.Array([[0.0, 1.0]]), "phi": ak.Array([[0.0, 1.0]])}
    )
    tracks = vector.zip(
        {"pt": ak.Array([[1.0, 2.0]]), "eta": ak.Array([[0.05, 5.0]]), "phi": ak.Array([[0.05, 5.0]])}
    )

    nearby_tracks, nearby_dR = match_tracks_to_jets(jets, tracks, dr_cut=0.5)

    # shape is [event][jet][nearby track]; jet0 keeps 1 track, jet1 keeps 0
    assert ak.num(nearby_tracks, axis=2).tolist() == [[1, 0]]
    assert nearby_dR.tolist()[0][0][0] == pytest.approx(0.0707, abs=1e-3)


# ------------------------------------------------------------ summarize_nearby_tracks


def test_summarize_nearby_tracks_reduces_over_the_track_axis_per_jet():
    # event with 2 jets: jet0 has 2 nearby tracks, jet1 has none
    tracks = vector.zip(
        {"pt": ak.Array([[[1.0, 2.0], []]]), "eta": ak.Array([[[0.0, 0.0], []]]), "phi": ak.Array([[[0.0, 0.0], []]])}
    )
    tracks = ak.with_field(tracks, ak.Array([[[0.2, 0.8], []]]), "score")
    dR = ak.Array([[[0.1, 0.3], []]])

    n_tracks, min_score, max_score, mean_score, min_dr = summarize_nearby_tracks(tracks, dR)

    assert n_tracks.tolist() == [[2, 0]]
    assert min_score.tolist()[0][0] == pytest.approx(0.2)
    assert max_score.tolist()[0][0] == pytest.approx(0.8)
    assert mean_score.tolist()[0][0] == pytest.approx(0.5)
    assert min_dr.tolist()[0][0] == pytest.approx(0.1)


def test_summarize_nearby_tracks_fills_missing_with_nan_for_no_nearby_tracks():
    tracks = vector.zip({"pt": ak.Array([[[]]]), "eta": ak.Array([[[]]]), "phi": ak.Array([[[]]])})
    tracks = ak.with_field(tracks, ak.Array([[[]]]), "score")
    dR = ak.Array([[[]]])

    n_tracks, min_score, max_score, mean_score, min_dr = summarize_nearby_tracks(tracks, dR)

    assert n_tracks.tolist() == [[0]]
    assert np.isnan(min_score.tolist()[0][0])
    assert np.isnan(max_score.tolist()[0][0])
    assert np.isnan(mean_score.tolist()[0][0])
    assert np.isnan(min_dr.tolist()[0][0])


# --------------------------------------------------------------------- iter_chunks


class FakeTree:
    def __init__(self, arr):
        self._arr = arr

    def arrays(self):
        return self._arr


class FakeUproot:
    """Stands in for the real `uproot` module: records what files were
    opened, and returns pre-built awkward arrays instead of reading ROOT."""

    def __init__(self, chunks_by_file):
        self.chunks_by_file = chunks_by_file
        self.opened = []

    def open(self, file):
        self.opened.append(file)
        return {"atlas_xaod_tree": FakeTree(self.chunks_by_file[file])}


def test_iter_chunks_yields_one_chunk_per_file_with_no_cap(monkeypatch):
    chunk1 = ak.Array([{}, {}])
    chunk2 = ak.Array([{}, {}, {}])
    fake_uproot = FakeUproot({"file1": chunk1, "file2": chunk2})
    monkeypatch.setattr("core.processing.uproot", fake_uproot)

    config = FetchConfig(max_events=None)
    chunks = list(iter_chunks(["file1", "file2"], config, "dataset"))

    assert [len(c) for c in chunks] == [2, 3]
    assert fake_uproot.opened == ["file1", "file2"]


def test_iter_chunks_truncates_final_chunk_at_max_events(monkeypatch):
    chunk = ak.Array([{}] * 5)
    fake_uproot = FakeUproot({"file1": chunk})
    monkeypatch.setattr("core.processing.uproot", fake_uproot)

    config = FetchConfig(max_events=3)
    chunks = list(iter_chunks(["file1"], config, "dataset"))

    assert len(chunks) == 1
    assert len(chunks[0]) == 3


def test_iter_chunks_stops_yielding_once_cap_reached(monkeypatch):
    """Once max_events is hit, iter_chunks stops yielding further chunks."""
    chunk = ak.Array([{}] * 5)
    fake_uproot = FakeUproot({"file1": chunk, "file2": chunk})
    monkeypatch.setattr("core.processing.uproot", fake_uproot)

    config = FetchConfig(max_events=5)
    chunks = list(iter_chunks(["file1", "file2"], config, "dataset"))

    assert len(chunks) == 1
    assert fake_uproot.opened == ["file1", "file2"]
