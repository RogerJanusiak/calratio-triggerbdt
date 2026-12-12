from pathlib import Path

from typer.testing import CliRunner

from calratiotriggerbdt.fetch.clear import app, discover_output_files

runner = CliRunner()


# ----------------------------------------------------------------- discover_output_files


def test_discover_output_files_finds_chunks_and_sidecars_only(tmp_path):
    (tmp_path / "sigA_000.parquet").write_text("")
    (tmp_path / "sigA_n_events.json").write_text("{}")
    (tmp_path / "bkgB_000.parquet").write_text("")
    (tmp_path / "report.pdf").write_text("")  # not fetch output, should be ignored
    (tmp_path / "notes.txt").write_text("")  # not fetch output, should be ignored

    files = discover_output_files(tmp_path)

    assert sorted(f.name for f in files) == [
        "bkgB_000.parquet", "sigA_000.parquet", "sigA_n_events.json",
    ]


def test_discover_output_files_empty_dir_returns_empty_list(tmp_path):
    assert discover_output_files(tmp_path) == []


# --------------------------------------------------------------------------- clear CLI


def test_clear_command_missing_dir_is_a_noop(tmp_path):
    missing = tmp_path / "does_not_exist"

    result = runner.invoke(app, [str(missing)])

    assert result.exit_code == 0
    assert "does not exist" in result.output


def test_clear_command_no_fetch_output_is_a_noop(tmp_path):
    (tmp_path / "report.pdf").write_text("")

    result = runner.invoke(app, [str(tmp_path)])

    assert result.exit_code == 0
    assert "nothing to clear" in result.output
    assert (tmp_path / "report.pdf").exists()


def test_clear_command_prompts_and_aborts_on_no(tmp_path):
    (tmp_path / "sigA_000.parquet").write_text("")
    (tmp_path / "sigA_n_events.json").write_text("{}")

    result = runner.invoke(app, [str(tmp_path)], input="n\n")

    assert result.exit_code != 0
    assert (tmp_path / "sigA_000.parquet").exists()
    assert (tmp_path / "sigA_n_events.json").exists()


def test_clear_command_prompts_and_deletes_on_yes(tmp_path):
    (tmp_path / "sigA_000.parquet").write_text("")
    (tmp_path / "sigA_n_events.json").write_text("{}")
    (tmp_path / "report.pdf").write_text("")

    result = runner.invoke(app, [str(tmp_path)], input="y\n")

    assert result.exit_code == 0
    assert not (tmp_path / "sigA_000.parquet").exists()
    assert not (tmp_path / "sigA_n_events.json").exists()
    assert (tmp_path / "report.pdf").exists()  # not fetch output, left alone


def test_clear_command_yes_flag_skips_prompt(tmp_path):
    (tmp_path / "sigA_000.parquet").write_text("")

    result = runner.invoke(app, [str(tmp_path), "--yes"])

    assert result.exit_code == 0
    assert not (tmp_path / "sigA_000.parquet").exists()
