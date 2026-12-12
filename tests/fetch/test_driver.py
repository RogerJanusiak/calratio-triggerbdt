import json

import awkward as ak
import pytest

from calratiotriggerbdt.core.config import DatasetInfo, FetchConfig
from calratiotriggerbdt.fetch.driver import run_fetch, write_chunk, write_fetch_metadata


def make_dataset_info(is_signal: bool = False) -> DatasetInfo:
    return DatasetInfo(dsid=1, is_signal=is_signal, tag="tag", mH=0, mS=0, ct=0)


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
        "sum_weight_total": 3.0,
    }


def test_run_fetch_aggregates_across_chunks_and_writes_output(monkeypatch, tmp_path):
    raw_chunk_1 = ak.Array({"runNumber": [1]*3, "eventNumber": [1, 2, 3]})  # length 3
    raw_chunk_2 = ak.Array({"runNumber": [1]*2, "eventNumber": [4, 5]})  # length 2

    def fake_iter_chunks(files, config, dataset):
        yield raw_chunk_1
        yield raw_chunk_2

    weight_sums = iter([100.0, 200.0])

    def fake_chunk_weight_sum(chunk):
        return next(weight_sums)

    rows_per_chunk = iter(
        [
            ak.Array([{"signal": True}, {"signal": False}]),  # 2 rows
            ak.Array([{"signal": True}, {"signal": True}, {"signal": False}]),  # 3 rows
        ]
    )

    def fake_transform_to_training(chunk, model, config, info, event_offset):
        return next(rows_per_chunk)

    monkeypatch.setattr("calratiotriggerbdt.fetch.driver.iter_chunks", fake_iter_chunks)
    monkeypatch.setattr("calratiotriggerbdt.fetch.driver.chunk_weight_sum", fake_chunk_weight_sum)
    monkeypatch.setattr("calratiotriggerbdt.fetch.driver.transform_to_training", fake_transform_to_training)

    output = str(tmp_path / "ds.parquet")
    config = FetchConfig()
    info = make_dataset_info()

    jet_count = run_fetch("my_dataset", files=[], info=info, config=config, output=output, model=object())

    assert jet_count == 5  # 2 + 3 rows

    written = ak.from_parquet(tmp_path / "ds_000.parquet")
    assert len(written) == 5

    meta = json.loads((tmp_path / "ds_n_events.json").read_text())
    assert meta["reserved_events"] == [[1, i] for i in range(1, 6)]
    assert meta["n_events"] == 5  # 3 + 2 raw chunk lengths
    assert meta["n_jets"] == 5
    assert meta["sum_weight_total"] == 300.0


def test_run_fetch_loads_model_when_none_given(monkeypatch, tmp_path):
    monkeypatch.setattr("calratiotriggerbdt.fetch.driver.iter_chunks", lambda files, config, dataset: iter([]))
    load_calls = []
    monkeypatch.setattr(
        "calratiotriggerbdt.fetch.driver.load_track_model", lambda path: load_calls.append(path) or object()
    )

    output = str(tmp_path / "ds.parquet")
    config = FetchConfig()
    info = make_dataset_info()

    run_fetch("my_dataset", files=[], info=info, config=config, output=output, model=None)

    assert load_calls == [config.track_model]
