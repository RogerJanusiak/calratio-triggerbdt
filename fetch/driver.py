import json
import logging
from typing import Optional

import awkward as ak
import uproot
import xgboost as xgb

from fetch.config import DatasetInfo, FetchConfig
from fetch.processing import chunk_weight_sum, transform_to_training
from fetch.query import load_track_model


def iter_chunks(files, config: FetchConfig, dataset: str):
    """Stream raw per-event chunks from one dataset's already-delivered files."""
    max_events = config.max_events
    seen = 0
    for file in files:
        chunk = uproot.open(file)["atlas_xaod_tree"].arrays()  # type: ignore
        if max_events is not None:
            remaining = max_events - seen
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
        seen += len(chunk)
        yield chunk

    logging.info(f"Read {seen:,} events from {dataset}")
    

def write_chunk(data_queue: list, output: str, file_index: int) -> bool:
    """
    Concatenate buffered rows and write one parquet chunk file.

    No-ops if there's nothing (or nothing surviving concatenation) to write.
    Returns whether a file was actually written.
    """
    if not data_queue:
        return False
    full = ak.concatenate(data_queue, axis=0)
    if len(full) == 0:
        return False
    ak.to_parquet(
        full,
        output.replace(".parquet", f"_{file_index:03d}.parquet"),
        compression="ZSTD",
        compression_level=-7,
    )
    return True


def write_fetch_metadata(
    output: str,
    dataset: str,
    info: DatasetInfo,
    n_events: int,
    n_jets: int,
    sum_weight_total: float,
) -> None:
    """Write the per-dataset `_n_events.json` sidecar."""
    with open(output.replace(".parquet", "_n_events.json"), "w") as f:
        json.dump(
            {
                "dataset": dataset,
                "dsid": info.dsid,
                "tag": info.tag,
                "is_signal": info.is_signal,
                "n_events": n_events,
                "n_jets": n_jets,
                "sum_weight_total": sum_weight_total,
            },
            f,
        )


def run_fetch(dataset: str, files, info: DatasetInfo, config: FetchConfig, output: str,
              model: Optional[xgb.Booster] = None) -> int:
    """
    Process one dataset's already-delivered ServiceX files and write its
    parquet. Returns the number of jets written.
    """
    if model is None:
        model = load_track_model(config.track_model)

    data_queue = []
    file_index = 0
    event_size = 0
    jet_count = 0
    n_signal = 0
    event_offset = 0
    sum_weight_total = 0.0

    for chunk in iter_chunks(files, config, dataset):
        if len(chunk) == 0:
            continue

        sum_weight_total += chunk_weight_sum(chunk)

        rows = transform_to_training(chunk, model, config, info, event_offset)
        event_offset += len(chunk)
        if len(rows) == 0:
            continue
        data_queue.append(rows)
        event_size += rows.nbytes
        jet_count += len(rows)
        n_signal += int(ak.sum(rows["signal"]))

        if (event_size / 1_073_741_824) >= 4:  # 4 GB in-memory
            write_chunk(data_queue, output, file_index)
            data_queue = []
            file_index += 1
            event_size = 0

    write_chunk(data_queue, output, file_index)

    write_fetch_metadata(
        output,
        dataset,
        info,
        n_events=event_offset,
        n_jets=jet_count,
        sum_weight_total=sum_weight_total,
    )

    logging.info(
        f"{dataset}: wrote {jet_count:,} jets from {event_offset:,} events "
        f"({n_signal:,} signal / {jet_count - n_signal:,} background)"
    )
    return jet_count