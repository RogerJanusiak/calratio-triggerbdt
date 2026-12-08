"""rjbdt.py's `fetch_callback` duplicates fetch/fetch.py's `fetch()` option
list and manually forwards each one to it - these tests exist because that
duplication can silently drift (a new fetch.py option not added here is just
dropped, with no error): they check every option reaches run_fetch with the
value the user passed.
"""

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from rjbdt import app

runner = CliRunner()


def test_fetch_forwards_only_flag_to_run_fetch():
    with patch("rjbdt.run_fetch") as mock_run_fetch:
        result = runner.invoke(app, ["fetch", "--only", "JZ4"])

    assert result.exit_code == 0, result.output
    assert mock_run_fetch.call_args.kwargs["only"] == "JZ4"


def test_fetch_only_defaults_to_none():
    with patch("rjbdt.run_fetch") as mock_run_fetch:
        result = runner.invoke(app, ["fetch"])

    assert result.exit_code == 0, result.output
    assert mock_run_fetch.call_args.kwargs["only"] is None
    assert mock_run_fetch.call_args.kwargs["daod"] is False


def test_fetch_forwards_daod_flag():
    with patch("rjbdt.run_fetch") as mock_run_fetch:
        result = runner.invoke(app, ["fetch", "--daod"])

    assert result.exit_code == 0, result.output
    assert mock_run_fetch.call_args.kwargs["daod"] is True


def test_fetch_clear_subcommand_does_not_trigger_a_fetch(tmp_path):
    with patch("rjbdt.run_fetch") as mock_run_fetch:
        result = runner.invoke(app, ["fetch", "clear", str(tmp_path), "--yes"])

    assert result.exit_code == 0, result.output
    mock_run_fetch.assert_not_called()


def test_pages_command_is_registered_and_reaches_combine_reports(tmp_path):
    with patch("pages.pages.combine_reports", return_value=["fetch"]) as mock_combine:
        result = runner.invoke(app, ["pages", "--output", str(tmp_path / "index.html")])

    assert result.exit_code == 0, result.output
    mock_combine.assert_called_once()
