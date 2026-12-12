import awkward as ak
import pandas as pd
import xgboost as xgb

from calratiotriggerbdt.core.config import DEFAULT_MODEL_PATH, DEFAULT_VETO_MODEL_PATH
from calratiotriggerbdt.core.processing import FEATURES, build_jets, build_tracks, match_tracks_to_jets, score_tracks, track_features

track_model_path = DEFAULT_MODEL_PATH
veto_model_path = DEFAULT_VETO_MODEL_PATH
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
    columns = {
        "jet_pt": jets.pt,
        "jet_eta": jets.eta,
        "jet_timing": jets.timing,
        "jet_width": jets.width,
        "jet_emf": jets.emf,
        **track_features(nearby_tracks.score, nearby_dR),
    }
    features = pd.DataFrame({name: ak.to_numpy(ak.flatten(columns[name])) for name in FEATURES})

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
