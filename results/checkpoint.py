"""Per-file result checkpoints, so an interrupted scan can be resumed.

A full `--all-events` scan is ~16k files and several hours of work, run on
an analysis-facility pod that gets recycled on a timer and has been killed
mid-run more than once. So every file's contribution is written out the
moment it is scored, and a later run skips any file that already has one -
an interrupted scan picks up where it left off instead of starting over.

Each checkpoint records which dataset and which file it came from, plus
everything needed to reproduce that file's contribution to the totals.
Writes are atomic (temp file + os.replace) because the process really does
get killed at arbitrary points: a half-written file would otherwise be
indistinguishable from a complete one on the next run, and would silently
corrupt the totals.

A checkpoint is only meaningful for the run that produced it - change the
score cuts or the veto model and the saved numbers no longer mean the same
thing - so a manifest of those inputs is written alongside and verified
before anything is reused.
"""

import json
import os
from hashlib import sha1
from pathlib import Path
from typing import Optional

import numpy as np

from results.utils import WeightedCounter

MANIFEST_NAME = "scan_manifest.json"


class ManifestMismatch(RuntimeError):
    """The existing checkpoints were produced with different scan inputs."""


def _file_key(file) -> str:
    """A filesystem-safe, collision-free name for one input file."""
    name = Path(str(file)).name
    digest = sha1(str(file).encode()).hexdigest()[:12]
    return f"{name}.{digest}.npz"


def path_for(checkpoint_dir: Path, dataset_name: str, file) -> Path:
    return Path(checkpoint_dir) / dataset_name / _file_key(file)


def manifest_for(
    score_cuts, all_events: bool, veto_model, jet_pt_cut, jet_pt_bins=None, llp_fiducial=None
) -> dict:
    """The settings a scan's checkpoints depend on. check_manifest refuses to
    resume if any of them changed, since per-file results scored under
    different settings can't be added together.

    jet_pt_bins: histograms only add if they share bin edges.
    llp_fiducial: the LLP selection (Lxy window, pt, |eta|) that decides which
    signal events count towards the efficiency.
    """
    manifest = {
        "score_cuts": [float(c) for c in np.asarray(score_cuts)],
        "all_events": bool(all_events),
        "veto_model": str(veto_model),
        "jet_pt_cut": float(jet_pt_cut),
        "jet_pt_bins": None,
        "llp_fiducial": None,
    }
    if jet_pt_bins is not None:
        manifest["jet_pt_bins"] = [float(b) for b in jet_pt_bins]
    if llp_fiducial is not None:
        manifest["llp_fiducial"] = {name: float(v) for name, v in llp_fiducial.items()}
    return manifest


def check_manifest(checkpoint_dir: Path, manifest: dict) -> None:
    """Write the manifest on first use, or verify it matches on resume.
    Raises ManifestMismatch if the settings have changed."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / MANIFEST_NAME

    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return

    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing != manifest:
        differing = sorted(
            k for k in set(existing) | set(manifest)
            if existing.get(k) != manifest.get(k)
        )
        raise ManifestMismatch(
            f"{checkpoint_dir} holds results from a scan with different settings "
            f"({', '.join(differing)}). Point --checkpoint-dir somewhere else, or "
            f"delete that directory to rescore from scratch."
        )


def write(checkpoint_dir: Path, dataset_name: str, dataset: str, file, result: Optional[dict]) -> None:
    """Record one file's contribution. `result` of None means the file had
    no rows in the window - still worth recording, so it isn't rescored."""
    path = path_for(checkpoint_dir, dataset_name, file)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset_name": dataset_name,
        "dataset": dataset,
        "source_file": str(file),
        "empty": result is None,
    }
    if result is not None:
        trigger = result["trigger_counter"]
        veto = result["veto_counter"]
        payload.update({
            "is_signal": result["is_signal"],
            "raw_sum_of_weights": result["raw_sum_of_weights"],
            "trigger_total_weight": trigger.total_weight,
            "trigger_total_weight_sq": trigger.total_weight_sq,
            "trigger_fired_weight": trigger.fired_weight,
            "veto_total_weight": veto.total_weight,
            "veto_total_weight_sq": veto.total_weight_sq,
            "veto_fired_weight": veto.fired_weight,
        })
        if not result["is_signal"]:
            # The binned spectrum, not the jets themselves: ~100 numbers
            # instead of ~112k per file, and the only form the figure
            # actually uses.
            payload["jet_pt_sum_w"] = result["jet_pt_sum_w"]
            payload["jet_pt_sum_w_sq"] = result["jet_pt_sum_w_sq"]

    # Temp file in the same directory, then rename: os.replace is atomic on
    # POSIX, so a kill at any moment leaves either the old state or the new
    # one, never a truncated file that the next run would trust.
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read(path: Path) -> Optional[dict]:
    """Rebuild one file's contribution, in the shape _process_file returns.
    None means the file contributed no rows."""
    with np.load(path, allow_pickle=False) as data:
        if bool(data["empty"]):
            return None

        trigger = WeightedCounter()
        trigger.total_weight = float(data["trigger_total_weight"])
        trigger.total_weight_sq = float(data["trigger_total_weight_sq"])
        trigger.fired_weight = data["trigger_fired_weight"]

        veto = WeightedCounter()
        veto.total_weight = float(data["veto_total_weight"])
        veto.total_weight_sq = float(data["veto_total_weight_sq"])
        veto.fired_weight = data["veto_fired_weight"]

        result = {
            "is_signal": bool(data["is_signal"]),
            "raw_sum_of_weights": float(data["raw_sum_of_weights"]),
            "trigger_counter": trigger,
            "veto_counter": veto,
        }
        if not result["is_signal"]:
            result["jet_pt_sum_w"] = data["jet_pt_sum_w"]
            result["jet_pt_sum_w_sq"] = data["jet_pt_sum_w_sq"]
        return result


def already_done(checkpoint_dir: Path, dataset_name: str, file) -> bool:
    return path_for(checkpoint_dir, dataset_name, file).exists()
