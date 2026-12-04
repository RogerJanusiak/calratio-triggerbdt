import awkward as ak
import numpy as np
import vector
import xgboost as xgb

from core.config import DatasetInfo, FetchConfig
from core.processing import (
    build_jets,
    build_tracks,
    leading_truth_jet_pt,
    llp_fiducial_mask,
    match_tracks_to_jets,
    score_tracks,
    summarize_nearby_tracks,
)


def chunk_weight_sum(chunk) -> float:
    """Sum one chunk's mcEventWeight, over every processed event."""
    return float(ak.sum(chunk["mcEventWeight"]))


def _jets_near_llps(chunk, jets, config: FetchConfig, llp_mask=None):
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


def compute_signal_label(chunk, jets, config: FetchConfig, info: DatasetInfo):
    """Per-jet signal label: True where a jet is within llp_jet_delta_r of a
    fiducial LLP (see llp_fiducial_mask). Jets near non-fiducial LLPs are False."""
    if not info.is_signal:
        return jets.pt < 0  # all False, same jagged structure

    return _jets_near_llps(chunk, jets, config, llp_fiducial_mask(chunk, config))


def compute_calratio_mask(jets, config: FetchConfig):
    """CalRatio cut: EMFrac<0 kept (NaN ratio, matches online), EMFrac>=1 rejected."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(1.0 / jets.emf - 1.0)
    return (jets.emf < 1) & (
        (log_ratio >= config.calratio_log_ratio_cut) | np.isnan(log_ratio)
    )


def transform_to_training(
    chunk, model: xgb.Booster, config: FetchConfig, info: DatasetInfo, event_offset: int = 0
):
    """Turn a raw per-event chunk into one row per jet, with kinematics, GEV/
    CalRatio pass flags, a summary of nearby tracks, and a signal label.
    Signal datasets keep only jets matched to any LLP, labelled signal only when
    the LLP is fiducial (the rest become background); background datasets keep
    every jet."""
    if len(chunk) == 0:
        return ak.Array([])

    chunk = ak.with_field(chunk, event_offset + np.arange(len(chunk)), "event_idx")
    chunk = ak.with_field(chunk, leading_truth_jet_pt(chunk), "leading_truth_jet_pt")

    jets = build_jets(chunk)
    track_scores = score_tracks(chunk, model)
    tracks = build_tracks(chunk, track_scores)
    nearby_tracks, nearby_dR = match_tracks_to_jets(jets, tracks, config.track_jet_delta_r)
    n_tracks, min_track_score, max_track_score, mean_track_score, min_track_dr = (
        summarize_nearby_tracks(nearby_tracks, nearby_dR)
    )
    is_llp = compute_signal_label(chunk, jets, config, info)
    passes_gev = jets.pt >= config.jet_pt_min
    passes_calratio = compute_calratio_mask(jets, config)

    if info.is_signal:
        mask = _jets_near_llps(chunk, jets, config)  # any LLP, fiducial or not
    else:
        mask = ~is_llp

    def per_jet(arr):
        return ak.flatten(arr[mask], axis=1)

    def per_event(name):
        return ak.flatten(ak.broadcast_arrays(chunk[name], jets.pt)[0][mask], axis=1)

    out = {
        # provenance
        # runNumber is unsigned, and dsid is -1 for a DID with no 6-digit dataset ID
        # (e.g. a user.* output dataset), so do the arithmetic in signed 64-bit.
        "dsid": ak.values_astype(per_event("runNumber"), np.int64) * 0 + info.dsid,
        "is_signal": per_event("runNumber") * 0 + int(info.is_signal),
        "mH": per_event("runNumber") * 0 + info.mH,
        "mS": per_event("runNumber") * 0 + info.mS,
        "ct": per_event("runNumber") * 0 + info.ct,
        "runNumber": per_event("runNumber"),
        "eventNumber": per_event("eventNumber"),
        "event_idx": per_event("event_idx"),
        "mcEventWeight": per_event("mcEventWeight"),
        "mu": per_event("mu"),
        "leading_truth_jet_pt": per_event("leading_truth_jet_pt"),
        # jet kinematics
        "jet_pt": per_jet(jets.pt),
        "jet_eta": per_jet(jets.eta),
        "jet_phi": per_jet(jets.phi),
        "jet_timing": per_jet(jets.timing),
        "jet_width": per_jet(jets.width),
        "jet_emf": per_jet(jets.emf),
        # trigger cuts, kept (not applied) so they can be filtered on later
        "passes_gev": per_jet(passes_gev),
        "passes_calratio": per_jet(passes_calratio),
        # target
        "signal": ak.values_astype(per_jet(is_llp), np.int32),
        # fixed-length per-jet summary of nearby tracks (see summarize_nearby_tracks)
        "n_tracks": per_jet(n_tracks),
        "min_track_score": per_jet(min_track_score),
        "max_track_score": per_jet(max_track_score),
        "mean_track_score": per_jet(mean_track_score),
        "min_track_dr": per_jet(min_track_dr),
        # nearby tracks - jagged, one list per jet
        "track_dr": per_jet(nearby_dR),
        "track_pt": per_jet(nearby_tracks.pt),
        "track_eta": per_jet(nearby_tracks.eta),
        "track_phi": per_jet(nearby_tracks.phi),
        "track_d0": per_jet(nearby_tracks.d0),
        "track_qOverP": per_jet(nearby_tracks.qOverP),
        "track_delta_z0": per_jet(nearby_tracks.delta_z0),
        "track_theta": per_jet(nearby_tracks.raw_theta),
        "track_pileup_score": per_jet(nearby_tracks.score),
    }

    n = len(out["jet_pt"])
    out["tag"] = ak.Array([info.tag] * n)

    return ak.Array(out)
