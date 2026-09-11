"""Per-event weight formulas shared by fetch/check.py's report plots and
train/training.py's BDT training - kept separate from both so neither has to
depend on the other's stack (check.py pulls in matplotlib/rich for report
rendering; training.py pulls in xgboost) just to compute a weight.
"""

import awkward as ak
import numpy as np

PB_TO_FB = 1000.0


def cross_section_weight(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0
) -> np.ndarray:
    """Per-jet background weight, cross-section-normalized across JZ slices.

    weight_i = mcEventWeight_i * (cross_section_pb * PB_TO_FB * filter_efficiency
               * k_factor * luminosity_fb) / sum_of_weights

    ``background_xsec`` is samples.yaml's ``background_xsec`` table (dsid ->
    cross_section_pb/filter_efficiency/k_factor/sum_of_weights - see that
    file for where those numbers come from).

    Unlike per_dsid_normalized_weight (which only fixes relative scale
    between dsids, and is a no-op on a single dsid's own density-normalized
    histogram), this changes each event's actual weight - it's needed
    whenever JZ slices are pooled together, since raw mcEventWeight only
    orders events correctly *within* one slice.
    """
    dsid = ak.to_numpy(rows["dsid"])
    weight = ak.to_numpy(rows["mcEventWeight"])
    out = np.zeros_like(weight, dtype=float)
    for one_dsid in np.unique(dsid):
        entry = background_xsec.get(int(one_dsid))
        if entry is None:
            raise KeyError(f"No background_xsec entry for dsid {one_dsid} - add it to samples.yaml")
        norm = (
            entry["cross_section_pb"] * PB_TO_FB
            * entry["filter_efficiency"]
            * entry.get("k_factor", 1.0)
            * luminosity_fb
            / entry["sum_of_weights"]
        )
        mask = dsid == one_dsid
        out[mask] = weight[mask] * norm
    return out
