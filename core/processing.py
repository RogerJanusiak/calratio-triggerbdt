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
    """Select barrel LLP decays within the configured transverse radius (mm)."""
    return (
        (chunk["llp_Lxy"] > config.llp_lxy_min)
        & (chunk["llp_Lxy"] < config.llp_lxy_max)
        & (chunk["llp_pt"] > config.llp_pt_min)
        & (np.abs(chunk["llp_eta"]) < config.llp_abs_eta_max)
    )


def jets_near_llps(chunk, jets, config: FetchConfig, llp_mask=None):
    """Return one match flag per jet, using only LLPs selected by llp_mask."""
    llps = vector.zip(
        {"pt": chunk["llp_pt"], "eta": chunk["llp_eta"], "phi": chunk["llp_phi"]}
    )
    if llp_mask is not None:
        llps = llps[llp_mask]
    llp_pairs = ak.cartesian({"jet": jets, "llp": llps}, axis=1, nested=True)
    dR_llp = llp_pairs["jet"].deltaR(llp_pairs["llp"])
    return ak.fill_none(ak.any(dR_llp < config.llp_jet_delta_r, axis=-1), False)


def file_num_entries(file) -> int:
    return uproot.open(file)["atlas_xaod_tree"].num_entries  # type: ignore


def leading_truth_jet_pt(chunk) -> np.ndarray:
    leading = ak.max(chunk["truth_jet_pt"], axis=1)
    return ak.to_numpy(ak.fill_none(leading, np.nan)).astype(np.float64)


def score_tracks(chunk, model: xgb.Booster):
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
    jets = vector.zip(
        {"pt": chunk["jet_pt"], "eta": chunk["jet_eta"], "phi": chunk["jet_phi"]}
    )
    jets = ak.with_field(jets, chunk["jet_timing"], "timing")
    width = chunk["jet_width"]
    width = ak.where(width == MISSING_JET_WIDTH, np.nan, width)
    jets = ak.with_field(jets, width, "width")
    jets = ak.with_field(jets, chunk["jet_emf"], "emf")
    return jets


def build_tracks(chunk, track_scores):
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


def track_features(scores, distances):
    """Reduce the track axis; jets without tracks get NaN for the extrema and mean."""
    return {
        "n_tracks": ak.num(distances, axis=-1),
        "min_track_score": ak.fill_none(ak.min(scores, axis=-1), np.nan),
        "max_track_score": ak.fill_none(ak.max(scores, axis=-1), np.nan),
        "mean_track_score": ak.fill_none(ak.mean(scores, axis=-1), np.nan),
        "min_track_dr": ak.fill_none(ak.min(distances, axis=-1), np.nan),
    }


def summarize_nearby_tracks(nearby_tracks, nearby_dR):
    return tuple(track_features(nearby_tracks.score, nearby_dR).values())


def passes_calratio(em_fraction, cut):
    """Negative EM fractions pass the online CalRatio cut."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(1.0 / em_fraction - 1.0)
    return (em_fraction < 1) & ((log_ratio >= cut) | np.isnan(log_ratio))
