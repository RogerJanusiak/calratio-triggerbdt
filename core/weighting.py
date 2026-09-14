"""Per-event weight formulas shared by fetch/check.py's report plots and
train/training.py's BDT training - kept separate from both so neither has to
depend on the other's stack (check.py pulls in matplotlib/rich for report
rendering; training.py pulls in xgboost) just to compute a weight.
"""

import json
from pathlib import Path

import awkward as ak
import numpy as np

PB_TO_FB = 1000.0


def sum_of_weights_from_fetch_output(output_dir: Path) -> dict[int, float]:
    """Per-dsid sum of mcEventWeight over every event `rjbdt fetch` processed,
    read from its `_n_events.json` sidecars (summed across datasets sharing a dsid)."""
    sums: dict[int, float] = {}
    for path in Path(output_dir).glob("*_n_events.json"):
        meta = json.loads(path.read_text())
        dsid = int(meta["dsid"])
        sums[dsid] = sums.get(dsid, 0.0) + float(meta["sum_weight_total"])
    return sums


def with_sum_of_weights(background_xsec: dict[int, dict], sum_of_weights: dict[int, float]) -> dict[int, dict]:
    """Copy of samples.yaml's background_xsec table with each dsid's runtime sum_of_weights filled in."""
    return {
        dsid: {**entry, "sum_of_weights": sum_of_weights[dsid]} if dsid in sum_of_weights else dict(entry)
        for dsid, entry in background_xsec.items()
    }


def cross_section_weight(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0
) -> np.ndarray:
    """Per-jet background weight, cross-section-normalized across JZ slices.

    weight_i = mcEventWeight_i * (cross_section_pb * PB_TO_FB * filter_efficiency
               * k_factor * luminosity_fb) / sum_of_weights

    ``background_xsec`` is samples.yaml's ``background_xsec`` table (dsid ->
    cross_section_pb/filter_efficiency/k_factor) with ``sum_of_weights``
    filled in at run time by ``with_sum_of_weights`` - the sum of
    mcEventWeight over every event processed for that dsid, before any
    selection. It must be the weight sum, not the event count: the JZ slices
    use biased pT-hat sampling, so their mcEventWeight is far from 1.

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
        if "sum_of_weights" not in entry:
            raise KeyError(
                f"No sum_of_weights for dsid {one_dsid} - fill it in with with_sum_of_weights "
                "(is this dataset's _n_events.json from rjbdt fetch missing?)"
            )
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


def per_dsid_normalized_weight(rows: ak.Array) -> np.ndarray:
    """mcEventWeight normalized per dsid to sum to 1.

    The convention already established for pooling signal benchmark points
    (training/veto_training/training.py, README.md#weighting): the ~44
    signal points' absolute mcEventWeight scales differ from each other by
    up to ~19 orders of magnitude, so pooling raw mcEventWeight across
    multiple dsids would let one benchmark point dominate. Normalizing each
    dsid's weight to its own sum first keeps every point's real internal
    event structure while giving every point equal total say once combined.
    Only matters when pooling multiple dsids together - a single dataset's
    own histogram is unaffected by this vs. raw mcEventWeight, since
    dividing every weight by the same constant doesn't change a
    density-normalized histogram's shape.
    """
    dsid = ak.to_numpy(rows["dsid"])
    weight = ak.to_numpy(rows["mcEventWeight"])
    out = np.zeros_like(weight, dtype=float)
    for one_dsid in np.unique(dsid):
        mask = dsid == one_dsid
        total = weight[mask].sum()
        out[mask] = weight[mask] / total if total != 0 else 0.0
    return out
