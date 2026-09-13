import logging

import awkward as ak
import numpy as np
import pandas as pd
import uproot
import vector
import xgboost as xgb

from core.config import FetchConfig

TRACK_SCORE_FEATURES = ["pt", "phi", "eta", "d0", "qOverP", "delta_z0", "theta"]


def iter_chunks(files, config: FetchConfig, dataset: str):
    """Stream raw per-event chunks from one dataset's already-delivered files."""
    max_events = config.max_events
    seen = 0
    for file in files:
        chunk = uproot.open(file)["atlas_xaod_tree"].arrays()  # type: ignore
        if max_events is not None:
            remaining = max_events - seen
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
        seen += len(chunk)
        yield chunk

    logging.info(f"Read {seen:,} events from {dataset}")


def score_tracks(chunk, model: xgb.Booster):
    """Run the track-pileup BDT on every track; returns jagged per-event scores."""
    n_tracks = ak.num(chunk["track_pt"], axis=1)
    if ak.sum(n_tracks) == 0:
        return ak.unflatten(np.array([], dtype=np.float32), n_tracks)

    delta_z0 = chunk["track_z0"] + chunk["track_vz"] - chunk["track_pv_z"]

    features = pd.DataFrame(
        {
            "pt": ak.to_numpy(ak.flatten(chunk["track_pt"])),
            "phi": ak.to_numpy(ak.flatten(chunk["track_phi"])),
            "eta": ak.to_numpy(ak.flatten(chunk["track_eta"])),
            "d0": ak.to_numpy(ak.flatten(chunk["track_d0"])),
            "qOverP": ak.to_numpy(ak.flatten(chunk["track_qOverP"])),
            "delta_z0": ak.to_numpy(ak.flatten(delta_z0)),
            "theta": ak.to_numpy(ak.flatten(chunk["track_theta"])),
        }
    )

    scores = model.predict(xgb.DMatrix(features[TRACK_SCORE_FEATURES]))
    return ak.unflatten(scores, n_tracks)


def build_jets(chunk):
    """Zip jet kinematics into a vector-aware record array with timing/width/emf."""
    jets = vector.zip(
        {"pt": chunk["jet_pt"], "eta": chunk["jet_eta"], "phi": chunk["jet_phi"]}
    )
    jets = ak.with_field(jets, chunk["jet_timing"], "timing")
    jets = ak.with_field(jets, chunk["jet_width"], "width")
    jets = ak.with_field(jets, chunk["jet_emf"], "emf")
    return jets


def build_tracks(chunk, track_scores):
    """
    Zip track kinematics into a vector-aware record array with its BDT score.

    Stored as raw_theta - a field named "theta" would corrupt vector's deltaR().
    """
    delta_z0 = chunk["track_z0"] + chunk["track_vz"] - chunk["track_pv_z"]
    tracks = vector.zip(
        {"pt": chunk["track_pt"], "eta": chunk["track_eta"], "phi": chunk["track_phi"]}
    )
    tracks = ak.with_field(tracks, chunk["track_d0"], "d0")
    tracks = ak.with_field(tracks, chunk["track_qOverP"], "qOverP")
    tracks = ak.with_field(tracks, delta_z0, "delta_z0")
    tracks = ak.with_field(tracks, chunk["track_theta"], "raw_theta")
    tracks = ak.with_field(tracks, track_scores, "score")
    return tracks


def match_tracks_to_jets(jets, tracks, dr_cut: float):
    """Every (jet, track) pair within dr_cut, nested per jet."""
    pairs = ak.cartesian({"jet": jets, "track": tracks}, axis=1, nested=True)
    dR = pairs["jet"].deltaR(pairs["track"])
    near = dR < dr_cut
    return pairs["track"][near], dR[near]


def summarize_nearby_tracks(nearby_tracks, nearby_dR):
    """
    Fixed-length, per-jet summary of a jet's nearby tracks: how many there
    are, and the min/max/mean of their track-pileup-BDT scores plus the
    min dR - the training features a hard dR-veto BDT actually needs,
    computed once here rather than downstream on every training run.

    ``nearby_tracks``/``nearby_dR`` are still event-nested at this point
    (shape event x jet x nearby-track - see match_tracks_to_jets), so the
    reduction is over axis=2, the innermost (track) axis. A jet with no
    nearby tracks reduces to None here, which fill_none turns into NaN -
    XGBoost handles NaN natively as a missing value rather than a
    fabricated finite number.
    """
    n_tracks = ak.num(nearby_dR, axis=2)
    min_track_score = ak.fill_none(ak.min(nearby_tracks.score, axis=2), np.nan)
    max_track_score = ak.fill_none(ak.max(nearby_tracks.score, axis=2), np.nan)
    mean_track_score = ak.fill_none(ak.mean(nearby_tracks.score, axis=2), np.nan)
    min_track_dr = ak.fill_none(ak.min(nearby_dR, axis=2), np.nan)
    return n_tracks, min_track_score, max_track_score, mean_track_score, min_track_dr
