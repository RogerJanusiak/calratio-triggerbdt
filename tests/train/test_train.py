import logging
from pathlib import Path

from typer.testing import CliRunner

from calratiotriggerbdt.train.train import app, set_logging

runner = CliRunner()


def test_set_logging_maps_verbosity_to_level():
    set_logging(0)
    assert logging.getLogger().level == logging.WARNING

    set_logging(1)
    assert logging.getLogger().level == logging.INFO

    set_logging(2)
    assert logging.getLogger().level == logging.DEBUG


def test_train_command_fails_when_input_dir_missing(tmp_path):
    missing = tmp_path / "does_not_exist"

    result = runner.invoke(app, [str(missing)])

    assert result.exit_code != 0


def test_train_command_fails_when_input_is_a_file(tmp_path):
    input_file = tmp_path / "not_a_dir"
    input_file.touch()

    result = runner.invoke(app, [str(input_file)])

    assert result.exit_code != 0


def test_train_command_invokes_training_with_defaults(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            input_dir=input_dir,
            output_model=output_model,
            plot_dir=plot_dir,
            report_path=report_path,
            apply_gev_cut=apply_gev_cut,
            apply_calratio_cut=apply_calratio_cut,
            weight_background=weight_background,
        ),
    )

    result = runner.invoke(app, [str(input_dir)])

    assert result.exit_code == 0
    assert captured["input_dir"] == input_dir
    assert captured["output_model"] == Path("models/veto_bdt_xgb.json")
    assert captured["plot_dir"] is None
    assert captured["report_path"] == Path("pages/train_report.html")  # report is on by default
    assert captured["apply_gev_cut"] is False
    assert captured["apply_calratio_cut"] is False
    assert captured["weight_background"] is False  # off by default


def test_train_command_passes_output_and_plot_dir_options(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output = tmp_path / "model.json"
    plot_dir = tmp_path / "plots"
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            input_dir=input_dir,
            output_model=output_model,
            plot_dir=plot_dir,
            apply_gev_cut=apply_gev_cut,
            apply_calratio_cut=apply_calratio_cut,
        ),
    )

    result = runner.invoke(
        app,
        [str(input_dir), "--output", str(output), "--plot-dir", str(plot_dir)],
    )

    assert result.exit_code == 0
    assert captured["input_dir"] == input_dir
    assert captured["output_model"] == output
    assert captured["plot_dir"] == plot_dir


def test_train_command_passes_custom_report_path(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    report_path = tmp_path / "my_report.html"
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            report_path=report_path
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--report-path", str(report_path)])

    assert result.exit_code == 0
    assert captured["report_path"] == report_path


def test_train_command_no_report_flag_disables_report(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            report_path=report_path
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--no-report"])

    assert result.exit_code == 0
    assert captured["report_path"] is None


def test_train_command_passes_gev_cut_option(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--gev-cut"])

    assert result.exit_code == 0
    assert captured["apply_gev_cut"] is True
    assert captured["apply_calratio_cut"] is False


def test_train_command_passes_calratio_cut_option(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--calratio-cut"])

    assert result.exit_code == 0
    assert captured["apply_gev_cut"] is False
    assert captured["apply_calratio_cut"] is True


def test_train_command_passes_both_cut_options(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--gev-cut", "--calratio-cut"])

    assert result.exit_code == 0
    assert captured["apply_gev_cut"] is True
    assert captured["apply_calratio_cut"] is True


def test_train_command_forwards_background_xsec_and_luminosity_from_config(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
        samples:
            signal: []
            background: []
        luminosity_fb: 3.0
        background_xsec:
            801165:
                cross_section_pb: 1.0
                filter_efficiency: 1.0
                k_factor: 1.0
                sum_of_weights: 1.0
    """)
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            background_xsec=background_xsec, luminosity_fb=luminosity_fb
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert captured["luminosity_fb"] == 3.0
    assert captured["background_xsec"][801165]["sum_of_weights"] == 1.0


def test_train_command_passes_weight_background_option(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    captured = {}

    monkeypatch.setattr(
        "calratiotriggerbdt.train.training.train",
        lambda input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False: captured.update(
            weight_background=weight_background
        ),
    )

    result = runner.invoke(app, [str(input_dir), "--weight-background"])

    assert result.exit_code == 0
    assert captured["weight_background"] is True


def test_train_command_propagates_training_exceptions(monkeypatch, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    def fake_train(input_dir, output_model, plot_dir=None, report_path=None, apply_gev_cut=False, apply_calratio_cut=False, background_xsec=None, luminosity_fb=1.0, weight_background=False):
        raise ValueError("No parquet files found")

    monkeypatch.setattr("calratiotriggerbdt.train.training.train", fake_train)

    result = runner.invoke(app, [str(input_dir)])

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
