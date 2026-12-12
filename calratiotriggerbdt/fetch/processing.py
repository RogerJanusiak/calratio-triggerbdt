import awkward as ak
import numpy as np
import xgboost as xgb

from calratiotriggerbdt.core.config import DatasetInfo, FetchConfig
from calratiotriggerbdt.core.processing import (
    build_jets,
    build_tracks,
    jets_near_llps,
    leading_truth_jet_pt,
    llp_fiducial_mask,
    match_tracks_to_jets,
    score_tracks,
    track_features,
    passes_calratio,
)


def chunk_weight_sum(chunk) -> float:
    return float(ak.sum(chunk["mcEventWeight"]))


def compute_signal_label(chunk, jets, config: FetchConfig, info: DatasetInfo):
    """Signal jets must match a fiducial LLP."""
    if not info.is_signal:
        return jets.pt < 0

    return jets_near_llps(chunk, jets, config, llp_fiducial_mask(chunk, config))


def compute_calratio_mask(jets, config: FetchConfig):
    return passes_calratio(jets.emf, config.calratio_log_ratio_cut)


def transform_to_training(
    chunk, model: xgb.Booster, config: FetchConfig, info: DatasetInfo, event_offset: int = 0
):
    """Signal samples keep jets near any LLP; only fiducial matches get label 1."""
    if len(chunk) == 0:
        return ak.Array([])

    chunk = ak.with_field(chunk, event_offset + np.arange(len(chunk)), "event_idx")
    chunk = ak.with_field(chunk, leading_truth_jet_pt(chunk), "leading_truth_jet_pt")

    jets = build_jets(chunk)
    track_scores = score_tracks(chunk, model)
    tracks = build_tracks(chunk, track_scores)
    nearby_tracks, nearby_dR = match_tracks_to_jets(jets, tracks, config.track_jet_delta_r)
    features = track_features(nearby_tracks.score, nearby_dR)
    is_llp = compute_signal_label(chunk, jets, config, info)
    passes_gev = jets.pt >= config.jet_pt_min
    passes_calratio = compute_calratio_mask(jets, config)

    if info.is_signal:
        mask = jets_near_llps(chunk, jets, config)
    else:
        mask = ~is_llp

    def per_jet(arr):
        return ak.flatten(arr[mask], axis=1)

    def per_event(name):
        return ak.flatten(ak.broadcast_arrays(chunk[name], jets.pt)[0][mask], axis=1)

    out = {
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
        "jet_pt": per_jet(jets.pt),
        "jet_eta": per_jet(jets.eta),
        "jet_phi": per_jet(jets.phi),
        "jet_timing": per_jet(jets.timing),
        "jet_width": per_jet(jets.width),
        "jet_emf": per_jet(jets.emf),
        "passes_gev": per_jet(passes_gev),
        "passes_calratio": per_jet(passes_calratio),
        "signal": ak.values_astype(per_jet(is_llp), np.int32),
        **{name: per_jet(values) for name, values in features.items()},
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
