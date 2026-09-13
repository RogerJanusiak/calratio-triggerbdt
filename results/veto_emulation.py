import os

import awkward as ak
import pandas as pd
import xgboost as xgb

from core.config import DEFAULT_MODEL_PATH
from core.processing import build_jets, build_tracks, match_tracks_to_jets, score_tracks, summarize_nearby_tracks
from core.features import FEATURES

track_model_path = DEFAULT_MODEL_PATH
veto_model_path = os.path.abspath("../veto_bdt_xgb.json")
track_jet_delta_r = 0.4

_track_model = None
_veto_bdt = None


def load_models():
    global _track_model, _veto_bdt
    if _track_model is None:
        _track_model = xgb.Booster()
        _track_model.load_model(str(track_model_path))
    if _veto_bdt is None:
        _veto_bdt = xgb.Booster()
        _veto_bdt.load_model(str(veto_model_path))
    return _track_model, _veto_bdt


def score(sample):
    track_model, veto_bdt = load_models()

    jets = build_jets(sample)
    track_scores = score_tracks(sample, track_model)
    tracks = build_tracks(sample, track_scores)
    nearby_tracks, nearby_dR = match_tracks_to_jets(jets, tracks, track_jet_delta_r)
    n_tracks, min_track_score, max_track_score, mean_track_score, min_track_dr = (
        summarize_nearby_tracks(nearby_tracks, nearby_dR)
    )

    features = pd.DataFrame({
        "jet_pt": ak.to_numpy(ak.flatten(jets.pt)),
        "jet_eta": ak.to_numpy(ak.flatten(jets.eta)),
        "jet_timing": ak.to_numpy(ak.flatten(jets.timing)),
        "jet_width": ak.to_numpy(ak.flatten(jets.width)),
        "jet_emf": ak.to_numpy(ak.flatten(jets.emf)),
        "n_tracks": ak.to_numpy(ak.flatten(n_tracks)),
        "min_track_score": ak.to_numpy(ak.flatten(min_track_score)),
        "max_track_score": ak.to_numpy(ak.flatten(max_track_score)),
        "mean_track_score": ak.to_numpy(ak.flatten(mean_track_score)),
        "min_track_dr": ak.to_numpy(ak.flatten(min_track_dr)),
    })[FEATURES]

    bdt_scores_flat = veto_bdt.predict(xgb.DMatrix(features))
    sample["bdt_score"] = ak.unflatten(bdt_scores_flat, ak.num(jets.pt))

    return sample


def apply_emulation(sample, score_cut=0.5, jet_pt_cut=30):
    if "bdt_score" not in sample.fields:
        sample = score(sample)

    jet_passed = (sample["jet_pt"] >= jet_pt_cut) & (sample["bdt_score"] >= score_cut)

    sample["jet_passed"] = jet_passed
    sample["passed"] = ak.any(jet_passed, axis=1)

    return sample
