import logging
from pathlib import Path
from typing import Optional

import typer

from fetch.config import DEFAULT_OUTPUT_DIR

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
        Path("veto_bdt_xgb.json"),
        "--output",
        "-o",
        help="Path to save the trained model (XGBoost JSON format)",
    ),
    plot_dir: Optional[Path] = typer.Option(
        None,
        "--plot-dir",
        help="If set, save the metric curve and score-distribution plots here",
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
    verbosity: int = typer.Option(
        0, "--verbose", "-v", count=True, help="-v for INFO, -vv for DEBUG"
    ),
):
    set_logging(verbosity)

    from .training import train as run_train

    run_train(
        input_dir,
        output,
        plot_dir,
        apply_gev_cut=gev_cut,
        apply_calratio_cut=calratio_cut,
    )


if __name__ == "__main__":
    app()
