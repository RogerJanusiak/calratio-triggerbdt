import awkward as ak
import numpy as np
import pandas as pd
import vector
import xgboost as xgb

from .config import DatasetInfo, FetchConfig

EVENT_IDX_TRAIN_MAX = 10_000
EVENT_IDX_VAL_MAX = 270_000

TRACK_SCORE_FEATURES = ["pt", "phi", "eta", "d0", "qOverP", "delta_z0", "theta"]


def chunk_weight_sums(chunk, event_offset: int) -> tuple[float, float, float]:
    """
    Sum one chunk's mcEventWeight into (train, val, total).

    Summed over every processed event, before the GEV mask - an event with
    no GEV-passing jet gets no row in the parquet at all, so this is the
    only place its weight is ever recorded. Needed for a weighted "true"
    denominator (background acceptance / signal efficiency against every
    processed event, not just the ones with a surviving jet) - see
    test_veto_bdt.ipynb's intro cell.
    """
    idx = event_offset + np.arange(len(chunk))
    w = ak.to_numpy(chunk["mcEventWeight"])
    train = float(w[idx < EVENT_IDX_TRAIN_MAX].sum())
    in_val = (idx >= EVENT_IDX_TRAIN_MAX) & (idx < EVENT_IDX_VAL_MAX)
    val = float(w[in_val].sum())
    total = float(w.sum())
    return train, val, total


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


def compute_signal_label(chunk, jets, config: FetchConfig, info: DatasetInfo):
    """Per-jet signal label: True where a jet is within llp_jet_delta_r of an LLP."""
    if not info.is_signal:
        return jets.pt < 0  # all False, same jagged structure

    llps = vector.zip(
        {"pt": chunk["llp_pt"], "eta": chunk["llp_eta"], "phi": chunk["llp_phi"]}
    )
    llp_pairs = ak.cartesian({"jet": jets, "llp": llps}, axis=1, nested=True)
    dR_llp = llp_pairs["jet"].deltaR(llp_pairs["llp"])
    return ak.fill_none(ak.any(dR_llp < config.llp_jet_delta_r, axis=-1), False)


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
    """Turn a raw per-event chunk into one row per jet - every jet regardless
    of the trigger's GEV/CalRatio cuts, except that signal datasets are
    restricted to LLP-matched jets (background only ever comes from JZ
    datasets - see the `mask` comment below).

    Each row carries the jet's kinematics, its signal label, whether it
    passes the GEV cut and whether it passes the CalRatio cut (as their own
    columns, so a cut can be applied - or changed - downstream without
    re-fetching), and the jagged list of every track within
    ``track_jet_delta_r`` (features + BDT score).

    ``event_offset`` is the number of events already processed for this
    dataset before this chunk, so ``event_idx`` is a 0-based, per-dataset,
    fetch-order event counter - downstream training can hold out the first
    N events per dataset by filtering on it.
    """
    if len(chunk) == 0:
        return ak.Array([])

    chunk = ak.with_field(chunk, event_offset + np.arange(len(chunk)), "event_idx")

    jets = build_jets(chunk)
    track_scores = score_tracks(chunk, model)
    tracks = build_tracks(chunk, track_scores)
    nearby_tracks, nearby_dR = match_tracks_to_jets(jets, tracks, config.track_jet_delta_r)
    is_llp = compute_signal_label(chunk, jets, config, info)
    passes_gev = jets.pt >= config.jet_pt_min
    passes_calratio = compute_calratio_mask(jets, config)

    mask = is_llp if info.is_signal else ~is_llp

    def per_jet(arr):
        return ak.flatten(arr[mask], axis=1)

    def per_event(name):
        return ak.flatten(ak.broadcast_arrays(chunk[name], jets.pt)[0][mask], axis=1)

    out = {
        # provenance
        "dsid": per_event("runNumber") * 0 + info.dsid,
        "is_signal": per_event("runNumber") * 0 + int(info.is_signal),
        "mH": per_event("runNumber") * 0 + info.mH,
        "mS": per_event("runNumber") * 0 + info.mS,
        "ct": per_event("runNumber") * 0 + info.ct,
        "runNumber": per_event("runNumber"),
        "eventNumber": per_event("eventNumber"),
        "event_idx": per_event("event_idx"),
        "mcEventWeight": per_event("mcEventWeight"),
        "mu": per_event("mu"),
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
