from pathlib import Path

import pytest

from calratiotriggerbdt.core.config import (
    FetchConfig,
    build_fetch_plan,
    jz_index,
    load_config,
    parse_dataset,
    sanitize_for_filename,
    validate_output_dir,
)


def test_datasets_returns_signal_true_then_background_false():
    config = FetchConfig(
        signal=["sig1"],
        background=["bkg1"],
    )

    datasets = config.datasets()
    assert datasets == [
        ("sig1", True),
        ("bkg1", False),
    ]


def test_num_files_for_returns_override_if_present():
    config = FetchConfig(
        num_files=1,
        num_files_overrides={"sig1": 5},
    )

    assert config.num_files_for("sig1") == 5
    assert config.num_files_for("bkg1") == 1


def test_load_config_splits_signal_and_background(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
        samples:
            signal:
                - sig1
            background:
                - bkg1
    """)

    config = load_config(config_file)

    assert config.signal == ["sig1"]
    assert config.background == ["bkg1"]


def test_load_config_reads_overrides(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
        samples:
            signal:
                - sig1
            background:
                - bkg1
        num_files_overrides:
            sig1: 80
            bkg1: 2
    """)

    config = load_config(config_file)
    assert config.num_files_overrides == {"sig1": 80, "bkg1": 2}


def test_load_config_reads_background_xsec_and_luminosity(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
        samples:
            signal:
                - sig1
            background:
                - bkg1
        luminosity_fb: 2.5
        background_xsec:
            801165:
                tag: JZ0
                cross_section_pb: 78580000000.0
                filter_efficiency: 0.9737051
                k_factor: 1.0
                sum_of_weights: 148849
    """)

    config = load_config(config_file)

    assert config.luminosity_fb == 2.5
    assert config.background_xsec[801165]["tag"] == "JZ0"
    assert config.background_xsec[801165]["sum_of_weights"] == 148849


def test_load_config_defaults_luminosity_and_background_xsec_when_absent(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
        samples:
            signal:
                - sig1
    """)

    config = load_config(config_file)

    assert config.luminosity_fb == 1.0
    assert config.background_xsec == {}


def test_load_config_raises_when_file_is_empty(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("")

    with pytest.raises(ValueError):
        load_config(config_file)


def test_validate_output_dir_raises_when_missing(tmp_path):
    missing = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        validate_output_dir(missing)


def test_validate_output_dir_raises_when_not_a_directory(tmp_path):
    not_a_dir = tmp_path / "some_file.txt"
    not_a_dir.write_text("")

    with pytest.raises(NotADirectoryError):
        validate_output_dir(not_a_dir)


def test_build_fetch_plan_skips_dataset_with_existing_first_chunk(tmp_path):
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ4.deriv.DAOD_LLP1"
    stem = sanitize_for_filename(dataset)
    (tmp_path / f"{stem}_000.parquet").write_text("")

    config = FetchConfig(output_dir=tmp_path, skip_existing=True)
    plan, n_skip = build_fetch_plan([(dataset, False)], config)

    assert plan == []
    assert n_skip == 1


def test_build_fetch_plan_includes_dataset_with_no_existing_output(tmp_path):
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ4.deriv.DAOD_LLP1"

    config = FetchConfig(output_dir=tmp_path, skip_existing=True)
    plan, n_skip = build_fetch_plan([(dataset, False)], config)

    assert n_skip == 0
    assert len(plan) == 1
    assert plan[0].dataset == dataset
    assert plan[0].is_signal is False
    assert plan[0].name == "0001_JZ4"


def test_build_fetch_plan_ignores_existing_output_when_skip_existing_is_false(tmp_path):
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ4.deriv.DAOD_LLP1"
    stem = sanitize_for_filename(dataset)
    (tmp_path / f"{stem}_000.parquet").write_text("")

    config = FetchConfig(output_dir=tmp_path, skip_existing=False)
    plan, n_skip = build_fetch_plan([(dataset, False)], config)

    assert n_skip == 0
    assert len(plan) == 1


def test_parse_dataset_parses_signal():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537567.MGPy8EG_A14NNPDF23_NNPDF31ME_mH125_mS35_ct2630.deriv.DAOD_LLP1.e8549_s4159_r15337_p6322"

    dataset_info = parse_dataset(dataset, is_signal=True)

    assert dataset_info.dsid == 537567
    assert dataset_info.is_signal is True
    assert dataset_info.tag == "mH125_mS35_ct2630"
    assert dataset_info.mH == 125
    assert dataset_info.mS == 35
    assert dataset_info.ct == 2630


def test_parse_dataset_parses_background():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ4.deriv.DAOD_LLP1.e8549_s4159_r15337_p6322"

    dataset_info = parse_dataset(dataset, is_signal=False)

    assert dataset_info.dsid == 537840
    assert dataset_info.is_signal is False
    assert dataset_info.tag == "JZ4"
    assert dataset_info.mH == 0
    assert dataset_info.mS == 0
    assert dataset_info.ct == 0


def test_parse_dataset_falls_back_to_unknown_tag():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME"

    dataset_info = parse_dataset(dataset, is_signal=False)

    assert dataset_info.dsid == 537840
    assert dataset_info.tag == "unknown"
    assert dataset_info.mH == 0
    assert dataset_info.mS == 0
    assert dataset_info.ct == 0


def test_jz_index_extracts_slice_number():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.801169.Py8EG_A14NNPDF23LO_jj_JZ4.deriv.DAOD_LLP1"

    assert jz_index(dataset) == 4


def test_jz_index_returns_none_for_non_jz_dataset():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_mH125_mS55_ct5320"

    assert jz_index(dataset) is None


def test_build_fetch_plan_keeps_original_index_when_earlier_dataset_is_skipped(tmp_path):
    skipped_dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ1.deriv.DAOD_LLP1"
    kept_dataset = "mc23_13p6TeV:mc23_13p6TeV.537841.MGPy8EG_A14NNPDF23_NNPDF31ME_JZ2.deriv.DAOD_LLP1"
    stem = sanitize_for_filename(skipped_dataset)
    (tmp_path / f"{stem}_000.parquet").write_text("")

    config = FetchConfig(output_dir=tmp_path, skip_existing=True)
    plan, n_skip = build_fetch_plan(
        [(skipped_dataset, False), (kept_dataset, False)], config
    )

    assert n_skip == 1
    assert len(plan) == 1
    assert plan[0].dataset == kept_dataset
    assert plan[0].index == 2
    assert plan[0].name == "0002_JZ2"


def test_parse_dataset_infers_dsid_from_jz_slice_when_run_number_is_absent():
    dataset = "mc23_13p6TeV:some_dataset_without_a_run_number_JZ4"

    dataset_info = parse_dataset(dataset, is_signal=False)

    assert dataset_info.dsid == 801169
    assert dataset_info.tag == "JZ4"


def test_sanitize_for_filename_replaces_special_characters():
    dataset = "mc23_13p6TeV:mc23_13p6TeV.537840.some_name"

    filename = sanitize_for_filename(dataset)
    assert filename == "mc23_13p6TeV_mc23_13p6TeV.537840.some_name"

def test_load_config_reads_inline_file_lists(tmp_path):
    config_file = tmp_path / "samples.yaml"
    config_file.write_text(
        "samples:\n  signal:\n    - 'user.x:ds1'\n"
        "file_lists:\n  'user.x:ds1':\n    - root://a//1.root\n    - root://a//2.root\n"
    )

    config = load_config(config_file)

    assert config.file_lists == {"user.x:ds1": ["root://a//1.root", "root://a//2.root"]}


def test_load_config_reads_file_lists_file_relative_to_config(tmp_path):
    import json

    (tmp_path / "files.json").write_text(json.dumps({"user.x:ds1": ["root://a//1.root"]}))
    config_file = tmp_path / "samples.yaml"
    config_file.write_text(
        "samples:\n  signal:\n    - 'user.x:ds1'\nfile_lists_file: files.json\n"
        "file_lists:\n  'user.x:ds2':\n    - root://a//9.root\n"
    )

    config = load_config(config_file)

    assert config.file_lists == {
        "user.x:ds1": ["root://a//1.root"],
        "user.x:ds2": ["root://a//9.root"],
    }


def test_bundled_aod_config_covers_every_dataset():
    from calratiotriggerbdt.core.config import DEFAULT_CONFIG_FILE, load_config

    config = load_config(DEFAULT_CONFIG_FILE)
    active = {did for did, _ in config.datasets()}
    assert set(config.file_lists) == active
    assert set(config.num_files_overrides) <= active
    assert all(config.file_lists[did] and config.num_files_for(did) > 0 for did in active)
    assert not config.output_dir.is_absolute()
