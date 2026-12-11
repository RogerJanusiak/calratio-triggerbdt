import json
from pathlib import Path

import awkward as ak
import numpy as np

PB_TO_FB = 1000.0


def sum_of_weights_from_fetch_output(output_dir: Path) -> dict[int, float]:
    sums: dict[int, float] = {}
    for path in Path(output_dir).glob("*_n_events.json"):
        meta = json.loads(path.read_text())
        dsid = int(meta["dsid"])
        sums[dsid] = sums.get(dsid, 0.0) + float(meta["sum_weight_total"])
    return sums


def with_sum_of_weights(background_xsec: dict[int, dict], sum_of_weights: dict[int, float]) -> dict[int, dict]:
    return {
        dsid: {**entry, "sum_of_weights": sum_of_weights[dsid]} if dsid in sum_of_weights else dict(entry)
        for dsid, entry in background_xsec.items()
    }


def expected_background_yield(entry: dict, luminosity_fb: float) -> float:
    return (entry["cross_section_pb"] * PB_TO_FB * luminosity_fb
            * entry["filter_efficiency"] * entry.get("k_factor", 1.0))


def cross_section_weight(
    rows: ak.Array, background_xsec: dict[int, dict], luminosity_fb: float = 1.0
) -> np.ndarray:
    """Scale each JZ slice to its expected yield at luminosity_fb."""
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
        norm = expected_background_yield(entry, luminosity_fb) / entry["sum_of_weights"]
        mask = dsid == one_dsid
        out[mask] = weight[mask] * norm
    return out


def per_dsid_normalized_weight(rows: ak.Array) -> np.ndarray:
    """Normalize each represented DSID to unit weight."""
    dsid = ak.to_numpy(rows["dsid"])
    weight = ak.to_numpy(rows["mcEventWeight"])
    out = np.zeros_like(weight, dtype=float)
    for one_dsid in np.unique(dsid):
        mask = dsid == one_dsid
        total = weight[mask].sum()
        out[mask] = weight[mask] / total if total != 0 else 0.0
    return out
