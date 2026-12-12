import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import uproot

from calratiotriggerbdt.core.config import sanitize_for_filename


class MissingTrainingMetadata(FileNotFoundError):
    """The training split cannot be identified for this dataset."""


def training_ids(directory: Path, dataset: str) -> set[tuple[int, int]]:
    stem = sanitize_for_filename(dataset)
    path = directory / f"{stem}_n_events.json"
    try:
        metadata = path.read_text()
    except FileNotFoundError as exc:
        raise MissingTrainingMetadata(f"Missing training metadata at {path}") from exc
    meta = json.loads(metadata)
    if meta["dataset"] != dataset:
        raise ValueError(f"Training metadata does not match {dataset}")
    if "reserved_events" in meta:
        if len(meta["reserved_events"]) != meta["n_events"]:
            raise ValueError(f"Incomplete training event list for {dataset}")
        return {tuple(pair) for pair in meta["reserved_events"]}

    # Legacy fetches recorded IDs only for events that produced training rows.
    reserved = set()
    row_count = 0
    for file in sorted(directory.glob(f"{stem}_[0-9]*.parquet")):
        table = pq.read_table(file, columns=["runNumber", "eventNumber"])
        reserved.update(zip(table["runNumber"].to_pylist(), table["eventNumber"].to_pylist()))
        row_count += len(table)
    if row_count != meta["n_jets"]:
        raise ValueError(f"Incomplete training parquet for {dataset}: {row_count} of {meta['n_jets']} rows")
    return reserved


def heldout_files(files, directory, dataset, all_events, *, include_unselected=False):
    reserved = training_ids(directory, dataset)
    remaining = None if all_events else 10_000
    for file in sorted(set(files), key=str):
        with uproot.open(file) as source:
            tree = source["atlas_xaod_tree"]
            columns = ["runNumber", "eventNumber"]
            if not include_unselected and "passedPreselection" in tree:
                columns.append("passedPreselection")
            ids = tree.arrays(columns, library="np")
        if "passedPreselection" in columns:
            candidates = np.flatnonzero(ids["passedPreselection"])
        else:
            candidates = np.arange(len(ids["runNumber"]))
        pairs = zip(ids["runNumber"][candidates].tolist(), ids["eventNumber"][candidates].tolist())
        keep = np.fromiter((pair not in reserved for pair in pairs), dtype=bool, count=len(candidates))
        entries = candidates[keep][:remaining]
        if not len(entries):
            continue
        yield file, None if len(entries) == len(ids["runNumber"]) else entries
        if remaining is not None:
            remaining -= len(entries)
            if remaining == 0:
                break


def selected_batches(file, entries):
    with uproot.open(file) as source:
        tree = source["atlas_xaod_tree"]
        offset = 0
        stop = None if entries is None else int(entries[-1]) + 1
        for batch in tree.iterate(entry_stop=stop, step_size=5000):
            if entries is None:
                yield batch
            else:
                end = offset + len(batch)
                positions = entries[np.searchsorted(entries, offset):np.searchsorted(entries, end)]
                if len(positions):
                    yield batch[positions - offset]
                offset = end
