from pathlib import Path

import awkward as ak
import pytest
import vector
import xgboost as xgb

from data_fetch.config import DatasetInfo, FetchConfig
from data_fetch.processing import (
    EVENT_IDX_TRAIN_MAX,
    EVENT_IDX_VAL_MAX,
    build_jets,
    build_tracks,
    chunk_weight_sums,
    compute_calratio_mask,
    compute_signal_label,
    match_tracks_to_jets,
    score_tracks,
    transform_to_training,
)

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"


def load_tiny_track_model() -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(str(TINY_TRACK_MODEL_PATH))
    return model


def make_dataset_info(is_signal: bool = False, **overrides) -> DatasetInfo:
    fields = dict(dsid=1, is_signal=is_signal, tag="tag", mH=0, mS=0, ct=0)
    fields.update(overrides)
    return DatasetInfo(**fields)


# --------------------------------------------------------------- chunk_weight_sums


def test_chunk_weight_sums_splits_into_train_val_total_buckets():
    chunk = ak.Array({"mcEventWeight": [1.0, 2.0, 3.0]})

    train, val, total = chunk_weight_sums(chunk, event_offset=EVENT_IDX_TRAIN_MAX - 1)

    # event 0 -> idx TRAIN_MAX-1 (train), event 1 -> idx TRAIN_MAX (val), event 2 -> idx TRAIN_MAX+1 (val)
    assert train == 1.0
    assert val == 5.0
    assert total == 6.0


def test_chunk_weight_sums_total_ignores_bucket_boundaries():
    chunk = ak.Array({"mcEventWeight": [1.0, 2.0]})

    train, val, total = chunk_weight_sums(chunk, event_offset=EVENT_IDX_VAL_MAX + 1000)

    assert train == 0.0
    assert val == 0.0
    assert total == 3.0  # unbounded, counts every event regardless of bucket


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


# ------------------------------------------------------------- compute_signal_label


def test_compute_signal_label_true_when_jet_near_llp():
    jets = vector.zip({"pt": ak.Array([[10.0]]), "eta": ak.Array([[0.0]]), "phi": ak.Array([[0.0]])})
    chunk = ak.Array(
        {
            "llp_pt": [[5.0]],
            "llp_eta": [[0.0]],
            "llp_phi": [[0.0]],
        }
    )
    config = FetchConfig(llp_jet_delta_r=0.4)
    info = make_dataset_info(is_signal=True)

    label = compute_signal_label(chunk, jets, config, info)

    assert label.tolist() == [[True]]


def test_compute_signal_label_false_when_no_llp_in_event():
    jets = vector.zip({"pt": ak.Array([[10.0]]), "eta": ak.Array([[0.0]]), "phi": ak.Array([[0.0]])})
    chunk = ak.Array({"llp_pt": [[]], "llp_eta": [[]], "llp_phi": [[]]})
    config = FetchConfig(llp_jet_delta_r=0.4)
    info = make_dataset_info(is_signal=True)

    label = compute_signal_label(chunk, jets, config, info)

    assert label.tolist() == [[False]]


def test_compute_signal_label_all_false_for_background():
    jets = vector.zip(
        {"pt": ak.Array([[10.0, 20.0]]), "eta": ak.Array([[0.0, 0.0]]), "phi": ak.Array([[0.0, 0.0]])}
    )
    config = FetchConfig(llp_jet_delta_r=0.4)
    info = make_dataset_info(is_signal=False)

    label = compute_signal_label(chunk=None, jets=jets, config=config, info=info)

    assert label.tolist() == [[False, False]]


# ------------------------------------------------------------ compute_calratio_mask


def test_compute_calratio_mask_edge_cases():
    config = FetchConfig(calratio_log_ratio_cut=1.2)
    jets = vector.zip(
        {
            "pt": ak.Array([[10.0, 10.0, 10.0, 10.0]]),
            "eta": ak.Array([[0.0, 0.0, 0.0, 0.0]]),
            "phi": ak.Array([[0.0, 0.0, 0.0, 0.0]]),
        }
    )
    # emf: negative (NaN ratio, kept), passes cut, fails cut, >=1 (always rejected)
    jets = ak.with_field(jets, ak.Array([[-0.1, 0.05, 0.5, 1.5]]), "emf")

    mask = compute_calratio_mask(jets, config)

    assert mask.tolist() == [[True, True, False, False]]


# ---------------------------------------------------------- transform_to_training


def make_full_chunk(is_signal: bool):
    fields = {
        "runNumber": [111],
        "eventNumber": [222],
        "mcEventWeight": [1.5],
        "mu": [30.0],
        "jet_pt": [[50.0, 5.0]],  # jet0 passes pt cut, jet1 fails
        "jet_eta": [[0.0, 0.0]],
        "jet_phi": [[0.0, 0.0]],
        "jet_timing": [[1.0, 1.0]],
        "jet_width": [[0.05, 0.05]],
        "jet_emf": [[0.05, 0.05]],  # passes calratio cut
        "track_pt": [[10.0]],
        "track_eta": [[0.01]],
        "track_phi": [[0.01]],
        "track_d0": [[0.01]],
        "track_qOverP": [[0.001]],
        "track_z0": [[1.0]],
        "track_vz": [[0.5]],
        "track_pv_z": [[0.5]],
        "track_theta": [[1.5]],
    }
    if is_signal:
        fields.update(llp_pt=[[40.0]], llp_eta=[[0.0]], llp_phi=[[0.0]])
    return ak.Array(fields)


def make_config() -> FetchConfig:
    return FetchConfig(
        jet_pt_min=30.0,
        calratio_log_ratio_cut=1.2,
        track_jet_delta_r=0.4,
        llp_jet_delta_r=0.4,
    )


def test_transform_to_training_returns_empty_for_empty_chunk():
    rows = transform_to_training(
        ak.Array([]), load_tiny_track_model(), make_config(), make_dataset_info(), event_offset=0
    )

    assert len(rows) == 0


def test_transform_to_training_keeps_every_jet_regardless_of_cuts():
    chunk = make_full_chunk(is_signal=True)
    info = make_dataset_info(is_signal=True, dsid=999, tag="mytag", mH=1, mS=2, ct=3)

    rows = transform_to_training(chunk, load_tiny_track_model(), make_config(), info, event_offset=100)

    assert len(rows) == 2  # both jet0 (pt=50) and jet1 (pt=5) are kept
    assert rows["jet_pt"].tolist() == [50.0, 5.0]
    assert rows["event_idx"].tolist() == [100, 100]
    assert rows["tag"].tolist() == ["mytag", "mytag"]
    assert rows["dsid"].tolist() == [999, 999]


def test_transform_to_training_marks_passes_gev_and_passes_calratio_per_jet():
    chunk = make_full_chunk(is_signal=True)
    info = make_dataset_info(is_signal=True)

    rows = transform_to_training(chunk, load_tiny_track_model(), make_config(), info)

    # jet0 (pt=50) passes GEV; jet1 (pt=5) fails it. Both pass CalRatio (emf=0.05).
    assert rows["passes_gev"].tolist() == [True, False]
    assert rows["passes_calratio"].tolist() == [True, True]


def test_transform_to_training_labels_signal_jet_near_llp():
    chunk = make_full_chunk(is_signal=True)
    info = make_dataset_info(is_signal=True)

    rows = transform_to_training(chunk, load_tiny_track_model(), make_config(), info)

    assert rows["signal"].tolist() == [1, 1]


def test_transform_to_training_background_has_no_signal_jets():
    chunk = make_full_chunk(is_signal=False)
    info = make_dataset_info(is_signal=False)

    rows = transform_to_training(chunk, load_tiny_track_model(), make_config(), info)

    assert rows["signal"].tolist() == [0, 0]


def test_transform_to_training_carries_nearby_track_onto_every_jet():
    chunk = make_full_chunk(is_signal=False)
    info = make_dataset_info(is_signal=False)

    rows = transform_to_training(chunk, load_tiny_track_model(), make_config(), info)

    assert rows["track_pt"].tolist() == [[10.0], [10.0]]
    assert len(rows["track_pileup_score"][0]) == 1
