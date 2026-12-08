import logging

import awkward as ak
import numpy as np
import pandas as pd
import uproot
import vector
import xgboost as xgb

from core.config import MISSING_JET_WIDTH, FetchConfig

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


def llp_fiducial_mask(chunk, config: FetchConfig):
    """Per-LLP mask: True for LLPs decaying in the calorimeter-border region
    (Lxy window, pt and |eta| cuts) that counts as signal truth."""
    return (
        (chunk["llp_Lxy"] > config.llp_lxy_min)
        & (chunk["llp_Lxy"] < config.llp_lxy_max)
        & (chunk["llp_pt"] > config.llp_pt_min)
        & (np.abs(chunk["llp_eta"]) < config.llp_abs_eta_max)
    )


def jets_near_llps(chunk, jets, config: FetchConfig, llp_mask=None):
    """Per-jet flag: True where a jet is within llp_jet_delta_r of an LLP
    (only those selected by `llp_mask`, if given)."""
    llps = vector.zip(
        {"pt": chunk["llp_pt"], "eta": chunk["llp_eta"], "phi": chunk["llp_phi"]}
    )
    if llp_mask is not None:
        llps = llps[llp_mask]
    llp_pairs = ak.cartesian({"jet": jets, "llp": llps}, axis=1, nested=True)
    dR_llp = llp_pairs["jet"].deltaR(llp_pairs["llp"])
    return ak.fill_none(ak.any(dR_llp < config.llp_jet_delta_r, axis=-1), False)


def file_num_entries(file) -> int:
    """One file's event count, read from the TTree's metadata only."""
    return uproot.open(file)["atlas_xaod_tree"].num_entries  # type: ignore


def leading_truth_jet_pt(chunk) -> np.ndarray:
    """Per-event leading truth jet pT in GeV; NaN for an event with no truth jets."""
    leading = ak.max(chunk["truth_jet_pt"], axis=1)
    return ak.to_numpy(ak.fill_none(leading, np.nan)).astype(np.float64)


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
    width = chunk["jet_width"]
    width = ak.where(width == MISSING_JET_WIDTH, np.nan, width)  # AOD: no HLT jet width
    jets = ak.with_field(jets, width, "width")
    jets = ak.with_field(jets, chunk["jet_emf"], "emf")
    return jets


def build_tracks(chunk, track_scores):
    """Zip track kinematics into a vector-aware record array with its BDT score."""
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
    """Per-jet summary of its nearby tracks: count, min/max/mean track-pileup
    score, and min dR. Missing values (a jet with no nearby tracks) come back
    as NaN."""
    n_tracks = ak.num(nearby_dR, axis=2)
    min_track_score = ak.fill_none(ak.min(nearby_tracks.score, axis=2), np.nan)
    max_track_score = ak.fill_none(ak.max(nearby_tracks.score, axis=2), np.nan)
    mean_track_score = ak.fill_none(ak.mean(nearby_tracks.score, axis=2), np.nan)
    min_track_dr = ak.fill_none(ak.min(nearby_dR, axis=2), np.nan)
    return n_tracks, min_track_score, max_track_score, mean_track_score, min_track_dr
