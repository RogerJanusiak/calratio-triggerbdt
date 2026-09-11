from pathlib import Path

import logging

from typer.testing import CliRunner

from fetch.config import DatasetInfo, FetchConfig, PlanItem
from fetch.fetch import app, fetch, run_plan, set_logging

runner = CliRunner()


def make_plan_item(name: str, index: int, is_signal: bool = True) -> PlanItem:
    return PlanItem(
        name=name,
        index=index,
        dataset=f"dataset_{name}",
        is_signal=is_signal,
        info=DatasetInfo(dsid=1, is_signal=is_signal, tag="tag", mH=0, mS=0, ct=0),
        output=Path(f"{name}.parquet"),
    )


def test_set_logging_maps_verbosity_to_level():
    set_logging(0)
    assert logging.getLogger().level == logging.WARNING

    set_logging(1)
    assert logging.getLogger().level == logging.INFO

    set_logging(2)
    assert logging.getLogger().level == logging.DEBUG


def test_fetch_applies_cli_overrides_onto_config(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(signal=["sig1"], background=["bkg1"], track_model=track_model)
    captured = {}

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())

    def fake_build_fetch_plan(datasets, config):
        captured["config"] = config
        return [], 0

    monkeypatch.setattr("fetch.config.build_fetch_plan", fake_build_fetch_plan)
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))

    result = runner.invoke(
        app,
        [
            "--output-dir", str(tmp_path),
            "--max-events", "999",
            "--num-files", "3",
        ],
    )

    assert result.exit_code == 0
    assert captured["config"].output_dir == tmp_path
    assert captured["config"].max_events == 999
    assert captured["config"].num_files == 3


def test_fetch_writes_check_report_by_default(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(signal=["sig1"], background=["bkg1"], track_model=track_model)
    captured = {}

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())
    monkeypatch.setattr("fetch.config.build_fetch_plan", lambda datasets, config: ([], 0))
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))
    monkeypatch.setattr(
        "fetch.check.write_check_report",
        lambda output_dir, report_path, background_xsec, luminosity_fb=1.0: captured.update(
            output_dir=output_dir, report_path=report_path
        )
        or (1, 0),
    )

    report_path = tmp_path / "my_report.html"
    result = runner.invoke(
        app, ["--output-dir", str(tmp_path), "--report-path", str(report_path)]
    )

    assert result.exit_code == 0, result.output
    assert captured["output_dir"] == tmp_path
    assert captured["report_path"] == report_path


def test_fetch_no_report_flag_skips_report(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(signal=["sig1"], background=["bkg1"], track_model=track_model)

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())
    monkeypatch.setattr("fetch.config.build_fetch_plan", lambda datasets, config: ([], 0))
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("write_check_report should not be called with --no-report")

    monkeypatch.setattr("fetch.check.write_check_report", fail_if_called)

    result = runner.invoke(app, ["--output-dir", str(tmp_path), "--no-report"])

    assert result.exit_code == 0, result.output


def test_fetch_raises_when_only_matches_no_datasets(monkeypatch):
    base_config = FetchConfig(signal=["sig1"], background=["bkg1"])

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)

    result = runner.invoke(app, ["--only", "no-such-dataset"])

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)


def test_fetch_skips_low_jz_background_by_default(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(
        signal=["sig1"],
        background=["mc23.801165.Py8EG_jj_JZ0.deriv", "mc23.801169.Py8EG_jj_JZ4.deriv"],
        track_model=track_model,
    )
    captured = {}

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())

    def fake_build_fetch_plan(datasets, config):
        captured["datasets"] = datasets
        return [], 0

    monkeypatch.setattr("fetch.config.build_fetch_plan", fake_build_fetch_plan)
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))

    result = runner.invoke(app, ["--output-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    kept = [d for d, _ in captured["datasets"]]
    assert "mc23.801169.Py8EG_jj_JZ4.deriv" in kept
    assert "mc23.801165.Py8EG_jj_JZ0.deriv" not in kept
    assert "sig1" in kept  # signal datasets are never filtered by JZ index


def test_fetch_all_jz_flag_includes_low_jz_background(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(
        signal=["sig1"],
        background=["mc23.801165.Py8EG_jj_JZ0.deriv", "mc23.801169.Py8EG_jj_JZ4.deriv"],
        track_model=track_model,
    )
    captured = {}

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())

    def fake_build_fetch_plan(datasets, config):
        captured["datasets"] = datasets
        return [], 0

    monkeypatch.setattr("fetch.config.build_fetch_plan", fake_build_fetch_plan)
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))

    result = runner.invoke(app, ["--output-dir", str(tmp_path), "--all-jz"])

    assert result.exit_code == 0, result.output
    kept = [d for d, _ in captured["datasets"]]
    assert "mc23.801165.Py8EG_jj_JZ0.deriv" in kept
    assert "mc23.801169.Py8EG_jj_JZ4.deriv" in kept


def test_fetch_only_flag_bypasses_default_low_jz_filter(monkeypatch, tmp_path):
    track_model = tmp_path / "model.json"
    track_model.touch()
    base_config = FetchConfig(
        signal=["sig1"],
        background=["mc23.801165.Py8EG_jj_JZ0.deriv", "mc23.801169.Py8EG_jj_JZ4.deriv"],
        track_model=track_model,
    )
    captured = {}

    monkeypatch.setattr("fetch.config.load_config", lambda path: base_config)
    monkeypatch.setattr("fetch.config.validate_output_dir", lambda output_dir: None)
    monkeypatch.setattr("fetch.query.load_track_model", lambda path: object())

    def fake_build_fetch_plan(datasets, config):
        captured["datasets"] = datasets
        return [], 0

    monkeypatch.setattr("fetch.config.build_fetch_plan", fake_build_fetch_plan)
    monkeypatch.setattr("fetch.fetch.run_plan", lambda plan, n_total, config, model: (0, 0, 0))

    result = runner.invoke(app, ["--output-dir", str(tmp_path), "--only", "JZ0"])

    assert result.exit_code == 0, result.output
    kept = [d for d, _ in captured["datasets"]]
    assert kept == ["mc23.801165.Py8EG_jj_JZ0.deriv"]


def test_run_plan_returns_zeros_and_skips_servicex_for_empty_plan(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("should not be called for an empty plan")

    monkeypatch.setattr("fetch.query.build_sample", fail_if_called)
    monkeypatch.setattr("fetch.query.deliver_all", fail_if_called)
    monkeypatch.setattr("fetch.driver.run_fetch", fail_if_called)

    n_ok, n_fail, total_jets = run_plan([], n_total=0, config=FetchConfig(), model=None)

    assert (n_ok, n_fail, total_jets) == (0, 0, 0)


def test_run_plan_counts_successes_and_sums_jets(monkeypatch):
    plan = [make_plan_item("a", 1), make_plan_item("b", 2)]

    monkeypatch.setattr("fetch.query.build_sample", lambda *a, **k: object())
    monkeypatch.setattr("fetch.query.deliver_all", lambda *a, **k: {"a": [], "b": []})
    monkeypatch.setattr("fetch.driver.run_fetch", lambda *a, **k: 10)

    n_ok, n_fail, total_jets = run_plan(plan, n_total=2, config=FetchConfig(), model=None)

    assert n_ok == 2
    assert n_fail == 0
    assert total_jets == 20


def test_run_plan_continues_after_one_dataset_fails(monkeypatch):
    plan = [make_plan_item("a", 1), make_plan_item("b", 2)]

    def fake_run_fetch(dataset, files, info, config, output, model=None):
        if dataset == "dataset_a":
            raise RuntimeError("boom")
        return 5

    monkeypatch.setattr("fetch.query.build_sample", lambda *a, **k: object())
    monkeypatch.setattr("fetch.query.deliver_all", lambda *a, **k: {"a": [], "b": []})
    monkeypatch.setattr("fetch.driver.run_fetch", fake_run_fetch)

    n_ok, n_fail, total_jets = run_plan(plan, n_total=2, config=FetchConfig(), model=None)

    assert n_ok == 1
    assert n_fail == 1
    assert total_jets == 5


def test_run_plan_counts_zero_jets_as_success(monkeypatch):
    plan = [make_plan_item("a", 1)]

    monkeypatch.setattr("fetch.query.build_sample", lambda *a, **k: object())
    monkeypatch.setattr("fetch.query.deliver_all", lambda *a, **k: {"a": []})
    monkeypatch.setattr("fetch.driver.run_fetch", lambda *a, **k: 0)

    n_ok, n_fail, total_jets = run_plan(plan, n_total=1, config=FetchConfig(), model=None)

    assert n_ok == 1
    assert n_fail == 0
    assert total_jets == 0
