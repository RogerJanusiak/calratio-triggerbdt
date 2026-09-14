from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import awkward as ak
import numpy as np

from core.config import FetchConfig, parse_dataset
from core.weighting import cross_section_weight, per_dsid_normalized_weight, with_sum_of_weights

import results.base_emulation as base_emulation
import results.queries as queries
import results.veto_emulation as veto_emulation
from results.utils import WeightedCounter

JET_PT_CUT = 30


def _init_worker(veto_model_path, track_model_path) -> None:
    # spawned worker processes don't inherit the main process's module
    # globals, so replicate results.py's --model override here.
    veto_emulation.veto_model_path = veto_model_path
    veto_emulation.track_model_path = track_model_path
    veto_emulation._veto_bdt = None
    veto_emulation._track_model = None


def _process_dataset(
    dataset: str,
    is_signal: bool,
    files,
    read_config: FetchConfig,
    all_events: bool,
    score_cuts: np.ndarray,
    background_xsec: dict,
    luminosity_fb: float,
) -> Optional[dict]:
    try:
        rows = queries.read_dataset_rows(files, read_config, dataset, all_events)
    except Exception as exc:
        return {"error": str(exc)}
    if rows is None:
        return None

    info = parse_dataset(dataset, is_signal)
    rows = ak.with_field(rows, info.dsid, "dsid")
    rows = ak.with_field(rows, info.tag, "tag")

    # Events with no jet passing the query's pt cut are kept (with empty jet
    # lists) so this sum covers every event in the window, not just survivors.
    if is_signal:
        weight = per_dsid_normalized_weight(rows)
    else:
        sum_of_weights = {info.dsid: float(ak.sum(rows["mcEventWeight"]))}
        weight = cross_section_weight(rows, with_sum_of_weights(background_xsec, sum_of_weights), luminosity_fb)

    base = base_emulation.apply_emulation(rows)
    scored = veto_emulation.score(rows)

    current_trigger_fired = ak.to_numpy(base["passed"])

    # any(jet_pt>=CUT & bdt_score>=cut) over jets == max(bdt_score among
    # jet_pt>=CUT jets) >= cut, for every cut at once.
    eligible_score = scored["bdt_score"][scored["jet_pt"] >= JET_PT_CUT]
    best_score = ak.to_numpy(ak.fill_none(ak.max(eligible_score, axis=1), -np.inf))
    veto_fired_matrix = best_score[:, None] >= score_cuts[None, :]

    result = {
        "is_signal": is_signal,
        "weight": weight,
        "current_trigger_fired": current_trigger_fired,
        "veto_fired_matrix": veto_fired_matrix,
    }
    if not is_signal:
        jet_weight = ak.broadcast_arrays(ak.Array(weight), rows["jet_pt"])[0]
        result["tag"] = ak.to_numpy(rows["tag"])[0]
        result["jet_pt"] = ak.to_numpy(ak.flatten(rows["jet_pt"]))
        result["jet_weight"] = ak.to_numpy(ak.flatten(jet_weight))
    return result


def run_scan(
    config: FetchConfig,
    score_cuts: np.ndarray,
    delivered: dict,
    all_events: bool = False,
    on_dataset=None,
    max_workers: Optional[int] = None,
) -> dict:
    """One pass over the data: scores every dataset against the current
    trigger emulation and every veto BDT score cut, and separately
    accumulates each background tag's weighted jet_pt spectrum (to verify
    the cross-section weighting itself, independent of either emulation).

    `delivered` is queries.deliver_all()'s own return value - fetching is
    the caller's job (deliver_all() renders its own Transform/Download bars,
    which don't nest cleanly inside another live display, so it needs to run
    before any progress bar of the caller's own is opened).

    By default this only covers the held-out test window (see
    queries.iter_data); pass `all_events=True` to run over every event in
    the fetched files instead.

    Datasets are independent of each other, so they're scored in a
    ProcessPoolExecutor of `max_workers` workers (default: one per CPU)
    instead of serially. `on_dataset`, if given, is called once per dataset
    in completion order (not the order in `config`).
    """
    current_trigger_signal = WeightedCounter()
    current_trigger_background = WeightedCounter()
    veto_signal = WeightedCounter(len(score_cuts))
    veto_background = WeightedCounter(len(score_cuts))
    background_jet_pt: dict[str, list] = {}

    results_map = delivered
    read_config = queries.held_out_read_config(config, all_events)

    jobs = []
    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        name = queries.dataset_name(i, info.tag)
        try:
            files = results_map[name]
        except KeyError as exc:
            print(f"skipping {name}: {exc}")
            continue
        jobs.append((name, dataset, is_signal, files))

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(veto_emulation.veto_model_path, veto_emulation.track_model_path),
    ) as pool:
        futures = {
            pool.submit(
                _process_dataset, dataset, is_signal, files, read_config,
                all_events, score_cuts, config.background_xsec, config.luminosity_fb,
            ): name
            for name, dataset, is_signal, files in jobs
        }
        for future in as_completed(futures):
            name = futures[future]
            if on_dataset is not None:
                on_dataset(name)

            result = future.result()
            if result is not None and "error" in result:
                print(f"skipping {name}: {result['error']}")
                continue
            if result is None:
                print(f"skipping {name}: no events{'' if all_events else ' in the test window'}")
                continue

            weight = result["weight"]
            current_trigger_fired = [result["current_trigger_fired"]]
            veto_fired = list(result["veto_fired_matrix"].T)

            if result["is_signal"]:
                current_trigger_signal.add(weight, current_trigger_fired)
                veto_signal.add(weight, veto_fired)
            else:
                current_trigger_background.add(weight, current_trigger_fired)
                veto_background.add(weight, veto_fired)
                background_jet_pt.setdefault(result["tag"], []).append(
                    (result["jet_pt"], result["jet_weight"])
                )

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
