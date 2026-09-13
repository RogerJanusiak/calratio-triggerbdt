"""The veto BDT's feature/label schema - shared between train/training.py
(which trains against it) and anything scoring the resulting model (e.g.
results/veto_emulation.py), so both sides can never drift apart.
"""

FEATURES = [
    "jet_pt", "jet_eta", "jet_timing", "jet_width", "jet_emf",
    "n_tracks", "min_track_score", "max_track_score", "mean_track_score", "min_track_dr",
]
LABEL = "signal"
