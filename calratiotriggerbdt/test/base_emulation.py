import awkward as ak
import numpy as np
import vector

from calratiotriggerbdt.core.processing import passes_calratio


def apply_emulation(
    sample,
    jet_pt_cut=30,
    log_ratio_cut=1.2,
    track_pt_cut=2,
    min_delta_r=0.2,
):
    gev_passed = sample["jet_pt"] >= jet_pt_cut
    calratio_passed = passes_calratio(sample["jet_emf"], log_ratio_cut)
    tracks = vector.zip({key: sample[f"track_{key}"] for key in ("pt", "eta", "phi")})
    tracks = tracks[tracks.pt >= track_pt_cut]
    jets = vector.zip({key: sample[f"jet_{key}"] for key in ("pt", "eta", "phi")})

    pairs = ak.cartesian({"jet": jets, "track": tracks}, nested=True)
    dR = pairs["jet"].deltaR(pairs["track"])

    min_dR_per_jet = ak.min(dR, axis=-1)
    min_dR_per_jet = ak.fill_none(min_dR_per_jet, np.inf)

    track_passed = min_dR_per_jet >= min_delta_r

    sample["jet_passed"] = gev_passed & calratio_passed & track_passed
    sample["passed"] = ak.any(sample["jet_passed"], axis=1)

    return sample
