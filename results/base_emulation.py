import awkward as ak
import numpy as np
import vector


def apply_emulation(
    sample,
    jet_pt_cut=30,
    log_ratio_cut=1.2,
    track_pt_cut=2,
    min_delta_r=0.2,
):
    jet_emf = sample["jet_emf"]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(1.0 / jet_emf - 1.0)

    gev_passed = sample["jet_pt"] >= jet_pt_cut
    calratio_passed = (jet_emf < 1) & (
        (log_ratio >= log_ratio_cut) | np.isnan(log_ratio)
    )

    track_data = sample[[
        "track_pt", "track_eta", "track_phi", "track_z0", "track_vz",
        "track_theta", "track_d0", "track_qOverP", "track_pv_z",
    ]]

    cut_track_data = track_data[track_data["track_pt"] >= track_pt_cut]

    tracks = vector.zip({
        "pt": cut_track_data["track_pt"],
        "eta": cut_track_data["track_eta"],
        "phi": cut_track_data["track_phi"],
    })
    jets = vector.zip({
        "pt": sample["jet_pt"],
        "eta": sample["jet_eta"],
        "phi": sample["jet_phi"],
    })

    pairs = ak.cartesian({"jet": jets, "track": tracks}, nested=True)
    dR = pairs["jet"].deltaR(pairs["track"])

    min_dR_per_jet = ak.min(dR, axis=-1)
    min_dR_per_jet = ak.fill_none(min_dR_per_jet, np.inf)

    track_passed = min_dR_per_jet >= min_delta_r

    sample["jet_passed"] = gev_passed & calratio_passed & track_passed
    sample["passed"] = ak.any(sample["jet_passed"], axis=1)

    return sample
