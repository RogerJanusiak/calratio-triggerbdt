import logging
from pathlib import Path
from typing import Optional

import typer

from core.config import DEFAULT_CONFIG_FILE, DEFAULT_OUTPUT_DIR, DEFAULT_VETO_MODEL_PATH

app = typer.Typer()


def set_logging(verbosity: int) -> None:
    level = (
        logging.WARNING
        if verbosity == 0
        else logging.INFO if verbosity == 1 else logging.DEBUG
    )
    logging.basicConfig(level=level, force=True)
    for h in logging.getLogger().handlers:
        h.setLevel(level)


@app.command()
def train(
    input_dir: Path = typer.Argument(
        DEFAULT_OUTPUT_DIR, exists=True, file_okay=False, dir_okay=True,
        help="Directory of fetch's output (all *.parquet files are used, "
        "defaults to the fetch default output dir)",
    ),
    output: Path = typer.Option(
        DEFAULT_VETO_MODEL_PATH,
        "--output",
        "-o",
        help="Path to save the trained model (XGBoost JSON format)",
    ),
    config_file: Path = typer.Option(
        DEFAULT_CONFIG_FILE,
        "--config",
        "-c",
        exists=True,
        help="YAML config to read background_xsec/luminosity_fb from, for "
        "cross-section-weighting background training rows across JZ slices "
        "(defaults to core/samples.yaml)",
    ),
    plot_dir: Optional[Path] = typer.Option(
        None,
        "--plot-dir",
        help="If set, also save the diagnostic plots here as standalone PNGs",
    ),
    report_path: Path = typer.Option(
        Path("train_report.html"),
        "--report-path",
        "-r",
        help="Where to write the training report (self-contained HTML with "
        "the training log and diagnostic plots)",
    ),
    report: bool = typer.Option(
        True,
        "--report/--no-report",
        help="Write the training report (on by default)",
    ),
    gev_cut: bool = typer.Option(
        False,
        "--gev-cut",
        help="Restrict training to jets passing the trigger's GEV cut "
        "(default: train on all jets)",
    ),
    calratio_cut: bool = typer.Option(
        False,
        "--calratio-cut",
        help="Restrict training to jets passing the trigger's CalRatio cut "
        "(default: train on all jets)",
    ),
    weight_background: bool = typer.Option(
        False,
        "--weight-background/--no-weight-background",
        help="Cross-section-weight background rows in the training split "
        "(default: off, so the BDT trains on all backgrounds flat/"
        "unweighted). Validation is always cross-section-weighted "
        "regardless of this setting.",
    ),
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    set_logging(verbosity)

    from core.config import load_config

    from .training import train as run_train

    config = load_config(config_file)

    run_train(
        input_dir,
        output,
        plot_dir,
        report_path=report_path if report else None,
        apply_gev_cut=gev_cut,
        apply_calratio_cut=calratio_cut,
        background_xsec=config.background_xsec,
        luminosity_fb=config.luminosity_fb,
        weight_background=weight_background,
    )


if __name__ == "__main__":
    app()
