from pathlib import Path

import xgboost as xgb
from servicex import Sample

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.fetch.query import build_sample, load_track_model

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


def test_build_sample_uses_explicit_file_list_instead_of_rucio():
    dataset = "user.someone:user.someone.crbdt.02.train.mH125_mS55_ct5320"
    urls = [f"root://fax.mwt2.org:1094//atlaslocalgroupdisk/f{i}.pool.root" for i in range(4)]
    config = FetchConfig(num_files=2, file_lists={dataset: urls})

    sample = build_sample("0001_x", dataset, is_signal=True, config=config)

    assert sample.Dataset.files == urls[:2]


def test_build_sample_file_list_is_uncapped_when_num_files_is_none():
    dataset = "user.someone:user.someone.crbdt.02.train.x"
    urls = ["root://a//1.root", "root://a//2.root", "root://a//3.root"]
    config = FetchConfig(num_files=None, file_lists={dataset: urls})

    sample = build_sample("0001_x", dataset, is_signal=True, config=config)

    assert sample.Dataset.files == urls


def test_build_sample_still_uses_rucio_for_datasets_without_a_file_list():
    config = FetchConfig(num_files=3, file_lists={"other:ds": ["root://a//1.root"]})

    sample = build_sample("0001_x", "mc23_13p6TeV:mc23.foo", is_signal=False, config=config)

    assert sample.Dataset.dataset == "mc23_13p6TeV:mc23.foo"
    assert sample.Dataset.num_files == 3
