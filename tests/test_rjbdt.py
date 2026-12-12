from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from calratiotriggerbdt.cli import app

runner = CliRunner()


def test_fetch_selects_dataset_and_format(tmp_path):
    from calratiotriggerbdt.core.config import FetchConfig

    model = tmp_path / "model.json"
    model.touch()
    for args, expected_format, expected_datasets in [
        ([], "aod", ["JZ3", "JZ4"]),
        (["--daod", "--only", "JZ4"], "daod", ["JZ4"]),
    ]:
        config = FetchConfig(output_dir=tmp_path, track_model=model, background=["JZ3", "JZ4"])
        with patch("calratiotriggerbdt.core.config.load_config", return_value=config), \
             patch("calratiotriggerbdt.fetch.query.load_track_model"), \
             patch("calratiotriggerbdt.core.config.build_fetch_plan", return_value=([], 0)) as plan:
            result = runner.invoke(app, ["fetch", "--no-report", *args])
        assert result.exit_code == 0, result.output
        datasets, selected_config = plan.call_args.args
        assert selected_config.input_format == expected_format
        assert [dataset for dataset, _ in datasets] == expected_datasets


def test_fetch_clear_subcommand_does_not_trigger_a_fetch(tmp_path):
    with patch("calratiotriggerbdt.fetch.fetch.run_plan") as mock_run_fetch:
        result = runner.invoke(app, ["fetch", "clear", str(tmp_path), "--yes"])

    assert result.exit_code == 0, result.output
    mock_run_fetch.assert_not_called()


def test_pages_command_is_registered_and_reaches_combine_reports(tmp_path):
    with patch("calratiotriggerbdt.pages.pages.combine_reports", return_value=["fetch"]) as mock_combine:
        result = runner.invoke(app, ["pages", "--output", str(tmp_path / "index.html")])

    assert result.exit_code == 0, result.output
    mock_combine.assert_called_once()


def test_scoring_command_is_named_test():
    help_result = runner.invoke(app, ["test", "--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "Score the veto BDT" in help_result.output
    assert runner.invoke(app, ["results", "--help"]).exit_code == 2


@pytest.mark.parametrize("option", ["--test-report", "--results-report"])
def test_pages_accepts_test_report_option_and_legacy_alias(tmp_path, option):
    report = tmp_path / "custom.html"
    with patch("calratiotriggerbdt.pages.pages.combine_reports", return_value=["results"]) as combine:
        result = runner.invoke(app, ["pages", option, str(report)])

    assert result.exit_code == 0, result.output
    assert combine.call_args.args[2] == report
