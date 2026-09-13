import awkward as ak
import numpy as np

from core.config import FetchConfig
from core.weighting import cross_section_weight, per_dsid_normalized_weight

import results.base_emulation as base_emulation
import results.queries as queries
import results.veto_emulation as veto_emulation
from results.utils import WeightedCounter

JET_PT_CUT = 30


def run_scan(config: FetchConfig, score_cuts: np.ndarray, all_events: bool = False, on_dataset=None) -> dict:
    """One pass over the data: scores every dataset against the current
    trigger emulation and every veto BDT score cut, and separately
    accumulates each background tag's weighted jet_pt spectrum (to verify
    the cross-section weighting itself, independent of either emulation).

    By default this only covers the held-out test window (see
    queries.iter_data); pass `all_events=True` to run over every event in
    the fetched files instead. `on_dataset`, if given, is forwarded to
    queries.iter_data - see its docstring.
    """
    current_trigger_signal = WeightedCounter()
    current_trigger_background = WeightedCounter()
    veto_signal = WeightedCounter(len(score_cuts))
    veto_background = WeightedCounter(len(score_cuts))
    background_jet_pt: dict[str, list] = {}

    for is_signal, rows in queries.iter_data(config, all_events=all_events, on_dataset=on_dataset):
        weight = (
            per_dsid_normalized_weight(rows)
            if is_signal
            else cross_section_weight(rows, config.background_xsec, config.luminosity_fb)
        )

        base = base_emulation.apply_emulation(rows)
        scored = veto_emulation.score(rows)

        current_trigger_fired = [ak.to_numpy(base["passed"])]

        # any(jet_pt>=CUT & bdt_score>=cut) over jets == max(bdt_score among
        # jet_pt>=CUT jets) >= cut, for every cut at once.
        eligible_score = scored["bdt_score"][scored["jet_pt"] >= JET_PT_CUT]
        best_score = ak.to_numpy(ak.fill_none(ak.max(eligible_score, axis=1), -np.inf))
        veto_fired_matrix = best_score[:, None] >= score_cuts[None, :]
        veto_fired = list(veto_fired_matrix.T)

        if is_signal:
            current_trigger_signal.add(weight, current_trigger_fired)
            veto_signal.add(weight, veto_fired)
        else:
            current_trigger_background.add(weight, current_trigger_fired)
            veto_background.add(weight, veto_fired)

            tag = ak.to_numpy(rows["tag"])[0]
            jet_weight = ak.broadcast_arrays(ak.Array(weight), rows["jet_pt"])[0]
            pt = ak.to_numpy(ak.flatten(rows["jet_pt"]))
            jw = ak.to_numpy(ak.flatten(jet_weight))
            background_jet_pt.setdefault(tag, []).append((pt, jw))

    background_jet_pt = {
        tag: (
            np.concatenate([pt for pt, _jw in chunks]),
            np.concatenate([jw for _pt, jw in chunks]),
        )
        for tag, chunks in background_jet_pt.items()
    }

    return {
        "current_trigger_signal": current_trigger_signal,
        "current_trigger_background": current_trigger_background,
        "veto_signal": veto_signal,
        "veto_background": veto_background,
        "background_jet_pt": background_jet_pt,
    }
