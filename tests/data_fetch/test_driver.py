import json

import awkward as ak
import pytest

from data_fetch.config import DatasetInfo, FetchConfig
from data_fetch.driver import iter_chunks, run_fetch, write_chunk, write_fetch_metadata


class FakeTree:
    def __init__(self, arr):
        self._arr = arr

    def arrays(self):
        return self._arr


class FakeUproot:
    """Stands in for the real `uproot` module: records what files were
    opened, and returns pre-built awkward arrays instead of reading ROOT."""

    def __init__(self, chunks_by_file):
        self.chunks_by_file = chunks_by_file
        self.opened = []

    def open(self, file):
        self.opened.append(file)
        return {"atlas_xaod_tree": FakeTree(self.chunks_by_file[file])}


def make_dataset_info(is_signal: bool = False) -> DatasetInfo:
    return DatasetInfo(dsid=1, is_signal=is_signal, tag="tag", mH=0, mS=0, ct=0)


def test_iter_chunks_yields_one_chunk_per_file_with_no_cap(monkeypatch):
    chunk1 = ak.Array([{}, {}])
    chunk2 = ak.Array([{}, {}, {}])
    fake_uproot = FakeUproot({"file1": chunk1, "file2": chunk2})
    monkeypatch.setattr("data_fetch.driver.uproot", fake_uproot)

    config = FetchConfig(max_events=None)
    chunks = list(iter_chunks(["file1", "file2"], config, "dataset"))

    assert [len(c) for c in chunks] == [2, 3]
    assert fake_uproot.opened == ["file1", "file2"]


def test_iter_chunks_truncates_final_chunk_at_max_events(monkeypatch):
    chunk = ak.Array([{}] * 5)
    fake_uproot = FakeUproot({"file1": chunk})
    monkeypatch.setattr("data_fetch.driver.uproot", fake_uproot)

    config = FetchConfig(max_events=3, max_events_overrides={})
    chunks = list(iter_chunks(["file1"], config, "dataset"))

    assert len(chunks) == 1
    assert len(chunks[0]) == 3


def test_iter_chunks_stops_yielding_once_cap_reached(monkeypatch):
    """
    Once `max_events` is hit exactly by an earlier file, iter_chunks stops
    yielding further chunks - but note it still opens (and fully reads) the
    next file before discovering the cap is exhausted, since the cap check
    happens after `uproot.open(...).arrays()`, not before.
    """
    chunk = ak.Array([{}] * 5)
    fake_uproot = FakeUproot({"file1": chunk, "file2": chunk})
    monkeypatch.setattr("data_fetch.driver.uproot", fake_uproot)

    config = FetchConfig(max_events=5)
    chunks = list(iter_chunks(["file1", "file2"], config, "dataset"))

    assert len(chunks) == 1
    assert fake_uproot.opened == ["file1", "file2"]


def test_write_chunk_writes_parquet_and_returns_true(tmp_path):
    rows = ak.Array([{"signal": True}, {"signal": False}])
    output = str(tmp_path / "ds.parquet")

    wrote = write_chunk([rows], output, file_index=0)

    assert wrote is True
    written = ak.from_parquet(tmp_path / "ds_000.parquet")
    assert len(written) == 2


def test_write_chunk_returns_false_for_empty_queue(tmp_path):
    output = str(tmp_path / "ds.parquet")

    wrote = write_chunk([], output, file_index=0)

    assert wrote is False
    assert not (tmp_path / "ds_000.parquet").exists()


def test_write_chunk_returns_false_when_nothing_survives_concatenation(tmp_path):
    output = str(tmp_path / "ds.parquet")

    wrote = write_chunk([ak.Array([])], output, file_index=0)

    assert wrote is False
    assert not (tmp_path / "ds_000.parquet").exists()


def test_write_fetch_metadata_writes_expected_json(tmp_path):
    output = str(tmp_path / "ds.parquet")
    info = make_dataset_info(is_signal=True)

    write_fetch_metadata(
        output,
        dataset="my_dataset",
        info=info,
        n_events=100,
        n_jets=42,
        sum_weight_train=1.0,
        sum_weight_val=2.0,
        sum_weight_total=3.0,
    )

    meta = json.loads((tmp_path / "ds_n_events.json").read_text())
    assert meta == {
        "dataset": "my_dataset",
        "dsid": 1,
        "tag": "tag",
        "is_signal": True,
        "n_events": 100,
        "n_jets": 42,
        "sum_weight_train": 1.0,
        "sum_weight_val": 2.0,
        "sum_weight_total": 3.0,
    }


def test_run_fetch_aggregates_across_chunks_and_writes_output(monkeypatch, tmp_path):
    raw_chunk_1 = ak.Array([{}, {}, {}])  # length 3
    raw_chunk_2 = ak.Array([{}, {}])  # length 2

    def fake_iter_chunks(files, config, dataset):
        yield raw_chunk_1
        yield raw_chunk_2

    weight_sums = iter([(1.0, 10.0, 100.0), (2.0, 20.0, 200.0)])

    def fake_chunk_weight_sums(chunk, event_offset):
        return next(weight_sums)

    rows_per_chunk = iter(
        [
            ak.Array([{"signal": True}, {"signal": False}]),  # 2 rows
            ak.Array([{"signal": True}, {"signal": True}, {"signal": False}]),  # 3 rows
        ]
    )

    def fake_transform_to_training(chunk, model, config, info, event_offset):
        return next(rows_per_chunk)

    monkeypatch.setattr("data_fetch.driver.iter_chunks", fake_iter_chunks)
    monkeypatch.setattr("data_fetch.driver.chunk_weight_sums", fake_chunk_weight_sums)
    monkeypatch.setattr("data_fetch.driver.transform_to_training", fake_transform_to_training)

    output = str(tmp_path / "ds.parquet")
    config = FetchConfig()
    info = make_dataset_info()

    jet_count = run_fetch("my_dataset", files=[], info=info, config=config, output=output, model=object())

    assert jet_count == 5  # 2 + 3 rows

    written = ak.from_parquet(tmp_path / "ds_000.parquet")
    assert len(written) == 5

    meta = json.loads((tmp_path / "ds_n_events.json").read_text())
    assert meta["n_events"] == 5  # 3 + 2 raw chunk lengths
    assert meta["n_jets"] == 5
    assert meta["sum_weight_train"] == 3.0
    assert meta["sum_weight_val"] == 30.0
    assert meta["sum_weight_total"] == 300.0


def test_run_fetch_loads_model_when_none_given(monkeypatch, tmp_path):
    monkeypatch.setattr("data_fetch.driver.iter_chunks", lambda files, config, dataset: iter([]))
    load_calls = []
    monkeypatch.setattr(
        "data_fetch.driver.load_track_model", lambda path: load_calls.append(path) or object()
    )

    output = str(tmp_path / "ds.parquet")
    config = FetchConfig()
    info = make_dataset_info()

    run_fetch("my_dataset", files=[], info=info, config=config, output=output, model=None)

    assert load_calls == [config.track_model]
