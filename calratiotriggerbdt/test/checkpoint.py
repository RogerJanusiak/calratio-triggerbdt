import json
import os
from hashlib import sha1
from pathlib import Path
from typing import Optional

import numpy as np

from calratiotriggerbdt.test.utils import WeightedCounter

MANIFEST_NAME = "scan_manifest.json"


class ManifestMismatch(RuntimeError):
    pass


def _file_key(file) -> str:
    name = Path(str(file)).name
    digest = sha1(str(file).encode()).hexdigest()[:12]
    return f"{name}.{digest}.npz"


def path_for(checkpoint_dir: Path, dataset_name: str, file) -> Path:
    return Path(checkpoint_dir) / dataset_name / _file_key(file)


def manifest_for(
    score_cuts, all_events: bool, veto_model, jet_pt_cut, jet_pt_bins=None, llp_fiducial=None
) -> dict:
    manifest = {
        "inclusive_schema": 2,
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
            "event_count": result.get("event_count", 0),
            "inclusive_count": result["inclusive_count"],
            "inclusive_weight_sq": result["inclusive_weight_sq"],
            "is_signal": result["is_signal"],
            "raw_sum_of_weights": result["raw_sum_of_weights"],
            "trigger_total_weight": trigger.total_weight,
            "trigger_total_weight_sq": trigger.total_weight_sq,
            "trigger_fired_count": trigger.fired_count,
            "trigger_fired_weight_sq": trigger.fired_weight_sq,
            "trigger_fired_weight": trigger.fired_weight,
            "veto_total_weight": veto.total_weight,
            "veto_total_weight_sq": veto.total_weight_sq,
            "veto_fired_count": veto.fired_count,
            "veto_fired_weight_sq": veto.fired_weight_sq,
            "veto_fired_weight": veto.fired_weight,
        })
        if not result["is_signal"]:
            payload["jet_pt_sum_w"] = result["jet_pt_sum_w"]
            payload["jet_pt_sum_w_sq"] = result["jet_pt_sum_w_sq"]

    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read(path: Path) -> Optional[dict]:
    with np.load(path, allow_pickle=False) as data:
        if bool(data["empty"]):
            return None

        if "inclusive_count" not in data:
            raise ManifestMismatch("Selected-only checkpoints cannot supply inclusive totals. Use a new checkpoint directory.")
        trigger = WeightedCounter()
        trigger.total_weight = float(data["trigger_total_weight"])
        trigger.total_weight_sq = float(data["trigger_total_weight_sq"])
        trigger.fired_count = data["trigger_fired_count"]
        trigger.fired_weight_sq = data["trigger_fired_weight_sq"]
        trigger.fired_weight = data["trigger_fired_weight"]

        veto = WeightedCounter()
        veto.total_weight = float(data["veto_total_weight"])
        veto.total_weight_sq = float(data["veto_total_weight_sq"])
        veto.fired_count = data["veto_fired_count"]
        veto.fired_weight_sq = data["veto_fired_weight_sq"]
        veto.fired_weight = data["veto_fired_weight"]

        result = {
            "event_count": int(data["event_count"]) if "event_count" in data else 0,
            "inclusive_count": int(data["inclusive_count"]),
            "inclusive_weight_sq": float(data["inclusive_weight_sq"]),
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
