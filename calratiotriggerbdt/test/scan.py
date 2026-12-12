import copy
import hashlib
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
import vector

from calratiotriggerbdt.core.config import FetchConfig, parse_dataset
from calratiotriggerbdt.core.processing import jets_near_llps, leading_truth_jet_pt, llp_fiducial_mask
from calratiotriggerbdt.core.weighting import expected_background_yield

import calratiotriggerbdt.test.base_emulation as base_emulation
import calratiotriggerbdt.test.checkpoint as checkpoint
from calratiotriggerbdt.test.split import MissingTrainingMetadata, heldout_files, selected_batches
import calratiotriggerbdt.test.queries as queries
import calratiotriggerbdt.test.veto_emulation as veto_emulation
from calratiotriggerbdt.test.utils import WeightedCounter

JET_PT_CUT = 30

JET_PT_BINS = np.logspace(np.log10(20.0), np.log10(10_000.0), 126)


def _llp_fiducial_params(config: FetchConfig) -> dict:
    return {
        "matched_jet_delta_r": config.llp_jet_delta_r,
        "lxy_min": config.llp_lxy_min,
        "lxy_max": config.llp_lxy_max,
        "pt_min": config.llp_pt_min,
        "abs_eta_max": config.llp_abs_eta_max,
    }


def _merge_into(accumulator: dict, result: Optional[dict]) -> None:
    if result is None:
        return
    accumulator["event_count"] += result.get("event_count", 0)
    accumulator["inclusive_count"] += result["inclusive_count"]
    accumulator["inclusive_weight_sq"] += result["inclusive_weight_sq"]
    accumulator["raw_sum_of_weights"] += result["raw_sum_of_weights"]
    accumulator["trigger_counter"] += result["trigger_counter"]
    accumulator["veto_counter"] += result["veto_counter"]
    if not result["is_signal"]:
        accumulator["jet_pt_sum_w"] += result["jet_pt_sum_w"]
        accumulator["jet_pt_sum_w_sq"] += result["jet_pt_sum_w_sq"]


def _available_cpus() -> int:
    cpus = os.cpu_count() or 1
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
                quota = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                period = int(f.read())
            if quota > 0:
                cpus = min(cpus, max(1, quota // period))
        except (OSError, ValueError):
            pass
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    return cpus


def _ensure_models(veto_model_path, track_model_path) -> None:
    if (veto_emulation.veto_model_path != veto_model_path
            or veto_emulation.track_model_path != track_model_path):
        veto_emulation.veto_model_path = veto_model_path
        veto_emulation.track_model_path = track_model_path
        veto_emulation._veto_bdt = None
        veto_emulation._track_model = None


def _run_on_process_pool(jobs, task_args, max_workers, on_worker_activity):
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_process_file, name, dataset, is_signal, file, entries, *task_args): name
            for name, dataset, is_signal, file, entries in jobs
        }
        if futures and on_worker_activity is not None:
            on_worker_activity(min(len(futures), max_workers), max_workers)
        for finished, future in enumerate(as_completed(futures), 1):
            if on_worker_activity is not None:
                remaining = len(futures) - finished
                on_worker_activity(min(remaining, max_workers), max_workers)
            yield futures[future], future.result()


def _dataset_weight_scale(
    is_signal: bool, dsid: int, raw_sum_of_weights: float, background_xsec: dict, luminosity_fb: float
) -> float:
    if raw_sum_of_weights == 0:
        return 0.0
    if is_signal:
        return 1.0 / raw_sum_of_weights
    entry = background_xsec.get(dsid)
    if entry is None:
        raise KeyError(f"No background_xsec entry for dsid {dsid} - add it to samples.yaml")
    return expected_background_yield(entry, luminosity_fb) / raw_sum_of_weights


def _process_file(
    name: str,
    dataset: str,
    is_signal: bool,
    file,
    entries: Optional[np.ndarray],
    all_events: bool,
    score_cuts: np.ndarray,
    checkpoint_dir=None,
    veto_model_path=None,
    track_model_path=None,
    config: Optional[FetchConfig] = None,
) -> Optional[dict]:
    try:
        if veto_model_path is not None:
            _ensure_models(veto_model_path, track_model_path)
        result = _score_file(dataset, is_signal, file, entries, all_events, score_cuts, config)
        if checkpoint_dir is not None:
            checkpoint.write(checkpoint_dir, name, dataset, file, result)
        return result
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _score_file(
    dataset, is_signal, file, entries, all_events, score_cuts, config: Optional[FetchConfig] = None
) -> Optional[dict]:
    info = parse_dataset(dataset, is_signal)
    config = config or FetchConfig()

    trigger_counter = WeightedCounter()
    veto_counter = WeightedCounter(len(score_cuts))
    inclusive_count = 0
    inclusive_weight_sq = 0.0
    event_count = 0
    raw_sum_of_weights = 0.0
    jet_pt_sum_w = np.zeros(len(JET_PT_BINS) - 1)
    jet_pt_sum_w_sq = np.zeros(len(JET_PT_BINS) - 1)
    any_rows = False

    for rows in selected_batches(file, entries):
        any_rows = True
        weights = ak.to_numpy(rows["mcEventWeight"]).astype(np.float64)
        inclusive_count += len(rows)
        raw_sum_of_weights += weights.sum()
        inclusive_weight_sq += np.dot(weights, weights)
        if is_signal:
            has_fiducial_llp = ak.to_numpy(ak.any(llp_fiducial_mask(rows, config), axis=1))
            rows = rows[has_fiducial_llp]
        if "passedPreselection" in rows.fields:
            # ServiceX may serialize boolean decisions as numeric 0/1 values.
            rows = rows[rows.passedPreselection == 1]
        elif config.active_trigger:
            raise ValueError("Inclusive results require passedPreselection. Refresh the ServiceX scoring inputs.")
        if not len(rows):
            continue
        event_count += len(rows)
        rows = ak.with_field(rows, info.dsid, "dsid")
        rows = ak.with_field(rows, info.tag, "tag")

        raw_weight = ak.to_numpy(rows["mcEventWeight"]).astype(np.float64)

        base = base_emulation.apply_emulation(rows)
        scored = veto_emulation.score(rows)

        trigger_passed = base["passed"]
        eligible = scored["jet_pt"] >= JET_PT_CUT
        if is_signal:
            jets = vector.zip({key: rows[f"jet_{key}"] for key in ("pt", "eta", "phi")})
            matched = jets_near_llps(rows, jets, config, llp_fiducial_mask(rows, config))
            trigger_passed = ak.any(base["jet_passed"] & matched, axis=1)
            eligible = eligible & matched
        trigger_counter.add(raw_weight, [ak.to_numpy(trigger_passed)])

        eligible_score = scored["bdt_score"][eligible]
        best_score = ak.to_numpy(ak.fill_none(ak.max(eligible_score, axis=1), -np.inf))
        veto_counter.add(raw_weight, list((best_score[:, None] >= score_cuts[None, :]).T))

        if not is_signal:
            leading_truth_pt = leading_truth_jet_pt(rows)
            finite = np.isfinite(leading_truth_pt)
            clipped = np.clip(leading_truth_pt[finite], JET_PT_BINS[0], JET_PT_BINS[-1])
            event_weight = raw_weight[finite]
            jet_pt_sum_w += np.histogram(clipped, bins=JET_PT_BINS, weights=event_weight)[0]
            jet_pt_sum_w_sq += np.histogram(clipped, bins=JET_PT_BINS, weights=event_weight**2)[0]

        del rows, base, scored, raw_weight

    if not any_rows:
        return None

    result = {
        "inclusive_count": inclusive_count,
        "inclusive_weight_sq": inclusive_weight_sq,
        "event_count": event_count,
        "is_signal": is_signal,
        "raw_sum_of_weights": raw_sum_of_weights,
        "trigger_counter": trigger_counter,
        "veto_counter": veto_counter,
    }
    if not is_signal:
        result["jet_pt_sum_w"] = jet_pt_sum_w
        result["jet_pt_sum_w_sq"] = jet_pt_sum_w_sq
    return result


def run_scan(
    config: FetchConfig,
    score_cuts: np.ndarray,
    delivered: dict,
    all_events: bool = True,
    on_dataset=None,
    on_file_progress=None,
    on_worker_activity=None,
    on_plan=None,
    on_resume_progress=None,
    max_workers: Optional[int] = None,
    checkpoint_dir=None,
    resume: bool = True,
) -> dict:
    """Score held-out events and combine the weighted counters across datasets."""
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        manifest = checkpoint.manifest_for(score_cuts, all_events, veto_emulation.veto_model_path,
                                           JET_PT_CUT, JET_PT_BINS, _llp_fiducial_params(config))
    split_hash = hashlib.sha256()
    status = {}
    coverage = {}

    jobs = []
    datasets = {}
    partial = {}
    file_counts = {}
    completed = {}
    resumed = 0

    all_datasets = config.datasets()
    for i, (dataset, is_signal) in enumerate(all_datasets, 1):
        if i > 1 and on_resume_progress is not None:
            on_resume_progress(i - 1, len(all_datasets))
        info = parse_dataset(dataset, is_signal)
        name = queries.dataset_name(i, info.tag)
        expected_files = config.file_lists.get(dataset)
        requested = (len(expected_files[:config.num_files_for(dataset)])
                     if expected_files is not None else config.num_files_for(dataset))
        delivery = delivered.get(name)
        delivered_files = list(delivery) if delivery is not None and (
            not hasattr(delivery, "valid") or delivery.valid()
        ) else []
        coverage[dataset] = (len(delivered_files), requested)
        if not delivered_files:
            status[dataset] = "ServiceX returned no usable files" if delivery is not None else "No delivery"
            logging.getLogger(__name__).warning("Skipping %s. %s.", name, status[dataset])
            continue
        try:
            files = list(heldout_files(delivered_files, config.output_dir, dataset, all_events, include_unselected=True))
        except MissingTrainingMetadata as exc:
            logging.getLogger(__name__).warning("Skipping %s. %s", name, exc)
            status[dataset] = "Skipped due to missing training metadata"
            continue
        if not files:
            status[dataset] = "No held-out events"
            logging.getLogger(__name__).warning("Skipping %s. No held-out events.", name)
            continue
        status[dataset] = "Scored"
        datasets[name] = (dataset, is_signal)
        file_counts[name] = len(files)
        completed[name] = 0
        partial[name] = {
            "inclusive_count": 0,
            "inclusive_weight_sq": 0.0,
            "event_count": 0,
            "raw_sum_of_weights": 0.0,
            "trigger_counter": WeightedCounter(),
            "veto_counter": WeightedCounter(len(score_cuts)),
            "jet_pt_sum_w": np.zeros(len(JET_PT_BINS) - 1),
            "jet_pt_sum_w_sq": np.zeros(len(JET_PT_BINS) - 1),
        }

        for file, entries in files:
            split_hash.update(f"{dataset}\0{file}\0".encode())
            split_hash.update(b"all" if entries is None else np.asarray(entries, dtype="<i8").tobytes())

            if resume and checkpoint_dir is not None and checkpoint.already_done(checkpoint_dir, name, file):
                _merge_into(partial[name], checkpoint.read(
                    checkpoint.path_for(checkpoint_dir, name, file)))
                completed[name] += 1
                resumed += 1
                continue
            jobs.append((name, dataset, is_signal, file, entries))

    if all_datasets and on_resume_progress is not None:
        on_resume_progress(len(all_datasets), len(all_datasets))

    if checkpoint_dir is not None:
        manifest["heldout_event_ids_v1"] = split_hash.hexdigest()
        checkpoint.check_manifest(checkpoint_dir, manifest)

    if on_plan is not None:
        on_plan(len(jobs), len(datasets), resumed)
    if on_dataset is not None:
        for name in datasets:
            if completed[name] == file_counts[name]:
                on_dataset(name)

    if max_workers is None:
        max_workers = _available_cpus()
    task_args = (all_events, score_cuts, checkpoint_dir,
                 veto_emulation.veto_model_path, veto_emulation.track_model_path, config)

    for name, result in _run_on_process_pool(jobs, task_args, max_workers, on_worker_activity):
        completed[name] += 1
        if on_file_progress is not None:
            on_file_progress(name, completed[name], file_counts[name])

        if result is not None and "error" in result:
            raise RuntimeError(f"Could not score {name}: {result['error']}")
        else:
            _merge_into(partial[name], result)

        if on_dataset is not None and completed[name] == file_counts[name]:
            on_dataset(name)

    scan = _combine_datasets(config, score_cuts, datasets, partial, full_trigger=False)
    scan["full_trigger"] = _combine_datasets(config, score_cuts, datasets, partial, full_trigger=True)
    backgrounds = [dataset for dataset, signal in datasets.values() if not signal]
    remaining = [dataset for dataset in backgrounds if parse_dataset(dataset, False).tag != "JZ1"]
    if len(remaining) < len(backgrounds):
        for view in (scan, scan["full_trigger"]):
            background = WeightedCounter(len(score_cuts))
            current = WeightedCounter()
            for dataset in remaining:
                _, base, veto = view["per_dataset"][dataset]
                background += veto
                current += base
            view["background_without_jz1"] = (background, current)
    scan["all_events"] = all_events
    scan["file_coverage"] = coverage
    scan["dataset_status"] = status
    return scan


def _combine_datasets(config, score_cuts, datasets, partial, *, full_trigger):
    current_trigger_signal = WeightedCounter()
    current_trigger_background = WeightedCounter()
    veto_signal = WeightedCounter(len(score_cuts))
    veto_background = WeightedCounter(len(score_cuts))
    background_jet_pt: dict[str, list] = {}

    per_dataset = {}
    inclusive_background_yield = 0.0

    for name, (dataset, is_signal) in datasets.items():
        totals = partial[name]
        info = parse_dataset(dataset, is_signal)
        current = copy.deepcopy(totals["trigger_counter"])
        veto = copy.deepcopy(totals["veto_counter"])
        if full_trigger:
            for counter in (current, veto):
                counter.total_weight = totals["raw_sum_of_weights"]
                counter.total_weight_sq = totals["inclusive_weight_sq"]
        # Equal signal-dataset weights for each view. Background uses the same
        # inclusive cross-section normalization for both numerators and denominators.
        normalization = veto.total_weight if is_signal else totals["raw_sum_of_weights"]
        scale = _dataset_weight_scale(is_signal, info.dsid, normalization,
                                      config.background_xsec, config.luminosity_fb)
        if not is_signal:
            inclusive_background_yield += scale * normalization
        for counter in (current, veto):
            counter.scale(scale)
        per_dataset[dataset] = (is_signal, current, veto)

        if is_signal:
            current_trigger_signal += current
            veto_signal += veto
        else:
            current_trigger_background += current
            veto_background += veto
            sum_w, sum_w_sq = background_jet_pt.setdefault(
                info.tag, [np.zeros(len(JET_PT_BINS) - 1), np.zeros(len(JET_PT_BINS) - 1)])
            sum_w += totals["jet_pt_sum_w"] * scale
            sum_w_sq += totals["jet_pt_sum_w_sq"] * scale**2

    background_jet_pt = {
        tag: (JET_PT_BINS, sum_w, sum_w_sq)
        for tag, (sum_w, sum_w_sq) in background_jet_pt.items()
    }

    return {
        "current_trigger_signal": current_trigger_signal,
        "current_trigger_background": current_trigger_background,
        "veto_signal": veto_signal,
        "veto_background": veto_background,
        "background_jet_pt": background_jet_pt,
        "inclusive_background_yield": inclusive_background_yield,
        "event_counts": {dataset: partial[name]["event_count"] for name, (dataset, _) in datasets.items()},
        "signal_datasets": config.signal,
        "score_cuts": np.asarray(score_cuts),
        "display_cut_index": int(np.argmin(np.abs(np.asarray(score_cuts) - 0.75))),
        "per_dataset": per_dataset,
        "fiducial": _llp_fiducial_params(config),
        "preselection_trigger": config.active_trigger,
        "inclusive_counts": {dataset: partial[name]["inclusive_count"] for name, (dataset, _) in datasets.items()},
    }
