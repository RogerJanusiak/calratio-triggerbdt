import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
import vector

from core.config import FetchConfig, parse_dataset
from core.processing import jets_near_llps, leading_truth_jet_pt, llp_fiducial_mask
from core.weighting import PB_TO_FB

import results.base_emulation as base_emulation
import results.checkpoint as checkpoint
import results.queries as queries
import results.veto_emulation as veto_emulation
from results.utils import WeightedCounter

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
    """Fold one file's raw (unscaled) contribution into its dataset's
    running total. Used both for files scored in this run and for files
    restored from checkpoints, so resuming can't drift from scoring."""
    if result is None:
        return
    accumulator["raw_sum_of_weights"] += result["raw_sum_of_weights"]
    accumulator["trigger_counter"] += result["trigger_counter"]
    accumulator["veto_counter"] += result["veto_counter"]
    if not result["is_signal"]:
        accumulator["jet_pt_sum_w"] += result["jet_pt_sum_w"]
        accumulator["jet_pt_sum_w_sq"] += result["jet_pt_sum_w_sq"]


def _available_cpus() -> int:
    """How many CPUs this process may actually use, reading the cgroup quota
    rather than trusting os.cpu_count()."""
    cpus = os.cpu_count() or 1
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:  # cgroup v1
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
                quota = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                period = int(f.read())
            if quota > 0:
                cpus = min(cpus, max(1, quota // period))
        except (OSError, ValueError):
            pass
    # sched_getaffinity catches CPU pinning, which the quota doesn't express
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    return cpus


def _ensure_models(veto_model_path, track_model_path) -> None:
    """Point this worker process's veto_emulation at the right model paths,
    reloading the boosters only if the paths actually changed."""
    if (veto_emulation.veto_model_path != veto_model_path
            or veto_emulation.track_model_path != track_model_path):
        veto_emulation.veto_model_path = veto_model_path
        veto_emulation.track_model_path = track_model_path
        veto_emulation._veto_bdt = None
        veto_emulation._track_model = None


def _run_on_process_pool(jobs, task_args, max_workers, on_worker_activity):
    """Score every job in a local process pool, yielding (name, result) as
    each finishes. Bounded by this process's own CPU quota."""
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        worker_count = pool._max_workers
        if on_worker_activity is not None:
            on_worker_activity(0, worker_count)

        futures = {
            pool.submit(_process_file, name, dataset, is_signal, file, event_offset, *task_args): name
            for name, dataset, is_signal, file, event_offset, _total in jobs
        }
        pending = set(futures)
        while pending:
            # Poll rather than block in as_completed() so on_worker_activity
            # keeps ticking between completions.
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            if on_worker_activity is not None:
                on_worker_activity(min(len(pending), worker_count), worker_count)
            for future in done:
                yield futures[future], future.result()


def _dataset_weight_scale(
    is_signal: bool, dsid: int, raw_sum_of_weights: float, background_xsec: dict, luminosity_fb: float
) -> float:
    """The constant a dataset's raw-mcEventWeight-weighted totals need
    multiplying by, once its true sum_of_weights is known."""
    if raw_sum_of_weights == 0:
        return 0.0
    if is_signal:
        return 1.0 / raw_sum_of_weights
    entry = background_xsec.get(dsid)
    if entry is None:
        raise KeyError(f"No background_xsec entry for dsid {dsid} - add it to samples.yaml")
    norm = (
        entry["cross_section_pb"] * PB_TO_FB
        * entry["filter_efficiency"]
        * entry.get("k_factor", 1.0)
        * luminosity_fb
    )
    return norm / raw_sum_of_weights


def _process_file(
    name: str,
    dataset: str,
    is_signal: bool,
    file,
    event_offset: int,
    all_events: bool,
    score_cuts: np.ndarray,
    checkpoint_dir=None,
    veto_model_path=None,
    track_model_path=None,
    config: Optional[FetchConfig] = None,
) -> Optional[dict]:
    """Score one file's rows from one dataset's held-out window - the unit of
    work a ProcessPoolExecutor worker gets. Returns a raw, unscaled partial
    result for run_scan to merge and rescale once the whole dataset is in."""
    try:
        if veto_model_path is not None:
            _ensure_models(veto_model_path, track_model_path)
        result = _score_file(dataset, is_signal, file, event_offset, all_events, score_cuts, config)
        if checkpoint_dir is not None:
            checkpoint.write(checkpoint_dir, name, dataset, file, result)
        return result
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _score_file(
    dataset, is_signal, file, event_offset, all_events, score_cuts, config: Optional[FetchConfig] = None
) -> Optional[dict]:
    """Score one file, a batch of events at a time, to bound peak memory.
    Signal events are restricted to those with at least one fiducial LLP
    (see llp_fiducial_mask), so the efficiency denominator and numerator
    both count only those events."""
    info = parse_dataset(dataset, is_signal)
    config = config or FetchConfig()

    trigger_counter = WeightedCounter()
    veto_counter = WeightedCounter(len(score_cuts))
    raw_sum_of_weights = 0.0
    jet_pt_sum_w = np.zeros(len(JET_PT_BINS) - 1)
    jet_pt_sum_w_sq = np.zeros(len(JET_PT_BINS) - 1)
    any_rows = False

    for rows in queries.iter_windowed_batches(file, event_offset, all_events):
        if is_signal:
            has_fiducial_llp = ak.to_numpy(ak.any(llp_fiducial_mask(rows, config), axis=1))
            rows = rows[has_fiducial_llp]
            if len(rows) == 0:
                continue
        any_rows = True
        rows = ak.with_field(rows, info.dsid, "dsid")
        rows = ak.with_field(rows, info.tag, "tag")

        raw_weight = ak.to_numpy(rows["mcEventWeight"]).astype(np.float64)
        raw_sum_of_weights += float(raw_weight.sum())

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

        # any(jet_pt>=CUT & bdt_score>=cut) over jets == max(bdt_score among
        # jet_pt>=CUT jets) >= cut, for every cut at once.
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

        # Drop this batch before reading the next, so only one is resident.
        del rows, base, scored, raw_weight

    if not any_rows:
        return None

    result = {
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
    all_events: bool = False,
    on_dataset=None,
    on_file_progress=None,
    on_worker_activity=None,
    on_plan=None,
    on_resume_progress=None,
    max_workers: Optional[int] = None,
    checkpoint_dir=None,
    resume: bool = True,
) -> dict:
    """One pass over the data: scores every dataset against the current
    trigger emulation and every veto BDT score cut, and separately
    accumulates each background tag's weighted leading-truth-jet_pt
    spectrum. Work is submitted one file at a time to a process pool, and
    `checkpoint_dir`, if given, makes the scan resumable. The `on_*`
    callbacks drive a caller's progress display."""
    current_trigger_signal = WeightedCounter()
    current_trigger_background = WeightedCounter()
    veto_signal = WeightedCounter(len(score_cuts))
    veto_background = WeightedCounter(len(score_cuts))
    background_jet_pt: dict[str, list] = {}

    inclusive_background_yield = 0.0

    results_map = delivered

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint.check_manifest(checkpoint_dir, checkpoint.manifest_for(
            score_cuts, all_events, veto_emulation.veto_model_path, JET_PT_CUT,
            JET_PT_BINS, llp_fiducial=_llp_fiducial_params(config)))

    # One job per file (post-filtering), grouped by the dataset it belongs
    # to so completed file results can be merged and, once a dataset's last
    # file is in, scaled and folded into the overall counters.
    jobs = []
    dataset_info: dict[str, tuple] = {}  # name -> (dataset, is_signal)
    pending_counts: dict[str, int] = {}  # name -> files not yet completed
    completed_files: dict[str, int] = {}  # name -> files finished, for the display
    partial: dict[str, dict] = {}  # name -> running unscaled accumulation
    resumed = 0  # files taken from checkpoints rather than rescored

    def _finalize_dataset(name: str) -> None:
        """Every file of this dataset is in - apply the deferred
        normalization and fold it into the run totals."""
        nonlocal current_trigger_signal, current_trigger_background
        nonlocal veto_signal, veto_background, inclusive_background_yield

        dataset, is_signal = dataset_info[name]
        info = parse_dataset(dataset, is_signal)
        p = partial.pop(name)
        scale = _dataset_weight_scale(
            is_signal, info.dsid, p["raw_sum_of_weights"],
            config.background_xsec, config.luminosity_fb,
        )
        if not is_signal:
            selected_weight = p["raw_sum_of_weights"]
            if selected_weight <= 0:
                raise ValueError(f"No positive scored background weight for {dataset}")
            inclusive_background_yield += scale * selected_weight
            if efficiencies[dataset] == 0:
                raise ValueError(f"Zero preselection efficiency for {dataset} with selected events")
            scale *= efficiencies[dataset]
        p["trigger_counter"].total_weight *= scale
        p["trigger_counter"].total_weight_sq *= scale**2
        p["trigger_counter"].fired_weight *= scale
        p["veto_counter"].total_weight *= scale
        p["veto_counter"].total_weight_sq *= scale**2
        p["veto_counter"].fired_weight *= scale

        if is_signal:
            current_trigger_signal += p["trigger_counter"]
            veto_signal += p["veto_counter"]
        else:
            current_trigger_background += p["trigger_counter"]
            veto_background += p["veto_counter"]
            # Σw scales linearly with the weight, Σw² quadratically.
            sum_w, sum_w_sq = background_jet_pt.setdefault(
                info.tag, [np.zeros(len(JET_PT_BINS) - 1), np.zeros(len(JET_PT_BINS) - 1)])
            sum_w += p["jet_pt_sum_w"] * scale
            sum_w_sq += p["jet_pt_sum_w_sq"] * scale**2

        if on_dataset is not None:
            on_dataset(name)

    all_datasets = config.datasets()
    total_datasets = len(all_datasets)

    def _plan_dataset(i: int, dataset: str, is_signal: bool) -> None:
        """Work out one dataset's file list and how much of it is already
        checkpointed, without scoring anything."""
        nonlocal resumed
        info = parse_dataset(dataset, is_signal)
        name = queries.dataset_name(i, info.tag)
        try:
            files = results_map[name]
        except KeyError as exc:
            print(f"skipping {name}: {exc}")
            return

        try:
            file_jobs = list(queries.iter_windowed_files(files, all_events))
        except Exception as exc:
            print(f"skipping {name}: {exc}")
            return
        if not file_jobs:
            print(f"skipping {name}: no events{'' if all_events else ' in the test window'}")
            return

        dataset_info[name] = (dataset, is_signal)
        pending_counts[name] = len(file_jobs)
        partial[name] = {
            "raw_sum_of_weights": 0.0,
            "trigger_counter": WeightedCounter(),
            "veto_counter": WeightedCounter(len(score_cuts)),
            "jet_pt_sum_w": np.zeros(len(JET_PT_BINS) - 1),
            "jet_pt_sum_w_sq": np.zeros(len(JET_PT_BINS) - 1),
        }
        total_files = len(file_jobs)
        completed_files[name] = 0

        for _file_number, file, event_offset, _total in file_jobs:
            if resume and checkpoint_dir is not None and checkpoint.already_done(checkpoint_dir, name, file):
                _merge_into(partial[name], checkpoint.read(
                    checkpoint.path_for(checkpoint_dir, name, file)))
                pending_counts[name] -= 1
                completed_files[name] += 1
                resumed += 1
                continue
            jobs.append((name, dataset, is_signal, file, event_offset, total_files))

    for i, (dataset, is_signal) in enumerate(all_datasets, 1):
        _plan_dataset(i, dataset, is_signal)
        if on_resume_progress is not None:
            on_resume_progress(i, total_datasets)

    scored_background = [dataset for dataset, is_signal in dataset_info.values() if not is_signal]
    efficiencies = queries.background_preselection_efficiencies(config, scored_background)

    if max_workers is None:
        max_workers = _available_cpus()

    if on_plan is not None:
        on_plan(len(jobs), len(pending_counts), resumed)

    # Datasets whose every file came back from a checkpoint have nothing to
    # queue, so no future will ever complete for them - finalize them here
    # or they'd be silently dropped from the totals on a resumed run.
    for name in [n for n, left in pending_counts.items() if left == 0]:
        _finalize_dataset(name)

    file_totals = {name: total for name, _d, _s, _f, _o, total in jobs}
    task_args = (all_events, score_cuts, checkpoint_dir,
                 veto_emulation.veto_model_path, veto_emulation.track_model_path, config)

    for name, result in _run_on_process_pool(jobs, task_args, max_workers, on_worker_activity):
        pending_counts[name] -= 1
        completed_files[name] += 1
        if on_file_progress is not None:
            # Files *finished*, so this reaches N/N exactly when the dataset
            # is done and its row comes off screen.
            on_file_progress(name, completed_files[name], file_totals[name])

        if result is not None and "error" in result:
            print(f"skipping a file in {name}: {result['error']}")
        else:
            # result None means the file's rows were entirely masked out -
            # nothing to merge, but it still counts as done.
            _merge_into(partial[name], result)

        if pending_counts[name] == 0:
            _finalize_dataset(name)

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
        "preselection_trigger": config.active_trigger,
        "preselection_efficiencies": efficiencies,
    }
