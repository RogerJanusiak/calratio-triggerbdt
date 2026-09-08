from pathlib import Path

import pytest
import xgboost as xgb
from servicex import Sample

from data_fetch.config import FetchConfig
from data_fetch.query import build_sample, deliver_all, load_track_model

TINY_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_model.json"


def test_load_track_model_returns_usable_booster():
    model = load_track_model(TINY_MODEL_PATH)

    assert isinstance(model, xgb.Booster)


def test_build_sample_sets_name_dataset_and_num_files():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.some_name"
    config = FetchConfig(num_files=1, num_files_overrides={dataset: 5})

    sample = build_sample("0001_JZ4", dataset, is_signal=False, config=config)

    assert isinstance(sample, Sample)
    assert sample.Name == "0001_JZ4"
    assert sample.Dataset.dataset == dataset
    assert sample.Dataset.num_files == 5
    assert sample.Query is not None


async def _fake_deliver_all_async(fake_results):
    return fake_results


def test_deliver_all_returns_the_delivered_results(monkeypatch):
    fake_results = {"0001_JZ4": ["file1.root"]}
    monkeypatch.setattr(
        "data_fetch.query._deliver_all_async",
        lambda samples, config: _fake_deliver_all_async(fake_results),
    )

    result = deliver_all(samples=[], config=FetchConfig())

    assert result == fake_results


def test_deliver_all_raises_when_servicex_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        "data_fetch.query._deliver_all_async",
        lambda samples, config: _fake_deliver_all_async({}),
    )

    with pytest.raises(ValueError):
        deliver_all(samples=[], config=FetchConfig())
