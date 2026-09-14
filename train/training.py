import contextlib
import glob
import io
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
import pandas as pd
import xgboost as xgb

from core.features import FEATURES, LABEL
from core.weighting import cross_section_weight, sum_of_weights_from_fetch_output, with_sum_of_weights

logger = logging.getLogger(__name__)


class _Tee(io.TextIOBase):
    """Writes to every given stream - used to mirror stdout into the report's
    log buffer while still printing live to the real terminal (plain
    `redirect_stdout(buffer)` would otherwise swallow XGBoost's
    `verbose_eval` progress table, which prints straight to stdout rather
    than going through `logging` - see xgboost.collective.communicator_print
    - so training would go silent on the console until the run finished)."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s: str) -> int:
        for stream in self._streams:
            stream.write(s)
        return len(s)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

VAL_FRAC = 0.2
SAMPLE_SIZE = 2_000_000
RANDOM_STATE = 42
METRIC = "auc"
NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 20

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": METRIC,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_STATE,
    "tree_method": "hist",
    "min_child_weight": 0,
}


def load_data(
    input_dir: Path,
    apply_gev_cut: bool = False,
    apply_calratio_cut: bool = False,
) -> pd.DataFrame:
    files = sorted(glob.glob(str(input_dir / "*.parquet")))
    if not files:
        raise ValueError(f"No parquet files found in {input_dir}")
    logger.info("Reading %d files from %s", len(files), input_dir)

    data = ak.concatenate([ak.from_parquet(f) for f in files])
    logger.info("%d total jet rows before selection", len(data))

    if apply_gev_cut:
        data = data[ak.to_numpy(data["passes_gev"])]
        logger.info("%d jet rows passing GEV cut", len(data))
    if apply_calratio_cut:
        data = data[ak.to_numpy(data["passes_calratio"])]
        logger.info("%d jet rows passing CalRatio cut", len(data))

    n_tracks = ak.num(data["track_pileup_score"], axis=1)
    min_track_score = ak.fill_none(ak.min(data["track_pileup_score"], axis=1), np.nan)
    max_track_score = ak.fill_none(ak.max(data["track_pileup_score"], axis=1), np.nan)
    mean_track_score = ak.fill_none(ak.mean(data["track_pileup_score"], axis=1), np.nan)
    min_track_dr = ak.fill_none(ak.min(data["track_dr"], axis=1), np.nan)

    df = pd.DataFrame(
        {
            "event_idx": ak.to_numpy(data["event_idx"]),
            "dsid": ak.to_numpy(data["dsid"]),
            "runNumber": ak.to_numpy(data["runNumber"]),
            "eventNumber": ak.to_numpy(data["eventNumber"]),
            "jet_pt": ak.to_numpy(data["jet_pt"]),
            "jet_eta": ak.to_numpy(data["jet_eta"]),
            "jet_timing": ak.to_numpy(data["jet_timing"]),
            "jet_width": ak.to_numpy(data["jet_width"]),
            "jet_emf": ak.to_numpy(data["jet_emf"]),
            "n_tracks": ak.to_numpy(n_tracks),
            "min_track_score": ak.to_numpy(min_track_score),
            "max_track_score": ak.to_numpy(max_track_score),
            "mean_track_score": ak.to_numpy(mean_track_score),
            "min_track_dr": ak.to_numpy(min_track_dr),
            "mcEventWeight": ak.to_numpy(data["mcEventWeight"]),
            LABEL: ak.to_numpy(data[LABEL]),
        }
    )

    logger.info("Class counts:\n%s", df[LABEL].value_counts())

    return df


def train(
    input_dir: Path,
    output_model: Path,
    plot_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    apply_gev_cut: bool = False,
    apply_calratio_cut: bool = False,
    background_xsec: Optional[dict[int, dict]] = None,
    luminosity_fb: float = 1.0,
    weight_background: bool = False,
) -> xgb.Booster:
    """
    Train the veto BDT. If `report_path` is set (the CLI defaults it on -
    see train.py), captures this whole run's log output (both this
    module's own `logger.info` calls and XGBoost's `verbose_eval` progress,
    which prints straight to stdout rather than going through `logging` -
    see xgboost.collective.communicator_print) and writes a self-contained
    HTML report alongside the model: that log, a summary table, and the
    standard diagnostic plots (see train/report.py).
    """
    log_buffer = io.StringIO()
    log_handler = logging.StreamHandler(log_buffer)
    log_handler.setFormatter(logging.Formatter("%(message)s"))
    log_handler.setLevel(logging.INFO)
    logger.addHandler(log_handler)
    previous_level = logger.level
    logger.setLevel(logging.INFO)  # capture INFO for the report regardless of the CLI's -v setting

    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log_buffer)):
            model, report_context = _run_training(
                input_dir, output_model, apply_gev_cut, apply_calratio_cut,
                background_xsec or {}, luminosity_fb, weight_background,
            )
    finally:
        logger.removeHandler(log_handler)
        logger.setLevel(previous_level)

    if plot_dir is not None or report_path is not None:
        from .report import (
            build_auc_curve_figure,
            build_feature_importance_figure,
            build_roc_figure,
            build_score_distribution_figure,
            weighted_roc_curve,
        )

        background_acceptance, signal_efficiency, auc = weighted_roc_curve(
            report_context["y_val"], report_context["val_scores"], report_context["w_val"]
        )
        figures = {
            f"{METRIC} curve": build_auc_curve_figure(report_context["evals_result"], METRIC),
            "score distribution (overtraining check)": build_score_distribution_figure(
                report_context["y_train"], report_context["train_scores"],
                report_context["y_val"], report_context["val_scores"],
            ),
            "ROC (val split)": build_roc_figure(background_acceptance, signal_efficiency, auc),
            "feature importance": build_feature_importance_figure(model),
        }

        if plot_dir is not None:
            plot_dir.mkdir(parents=True, exist_ok=True)
            for name, fig in figures.items():
                slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                fig.savefig(plot_dir / f"{slug}.png", bbox_inches="tight")
            logger.info("Plots saved to %s", plot_dir)

        if report_path is not None:
            from .report import render_training_report

            summary_rows = [
                ("Train rows", f"{report_context['n_train']:,}"),
                ("Val rows", f"{report_context['n_val']:,}"),
                ("Background weighted for training", str(weight_background)),
                ("scale_pos_weight", f"{report_context['scale_pos_weight']:.6g}"),
                ("Best iteration", str(model.best_iteration)),
                (f"Best val {METRIC}", f"{model.best_score:.6g}"),
                ("Val ROC AUC (background acceptance vs signal efficiency)", f"{auc:.6g}"),
                ("Model output", str(output_model)),
            ]
            # render_training_report (via figure_to_data_uri) closes every
            # figure once it's embedded - do this after plot_dir's own
            # savefig calls above, which need the figures still open.
            render_training_report(log_buffer.getvalue(), summary_rows, figures, report_path)
            logger.info("Training report written to %s", report_path)
        elif plot_dir is not None:
            import matplotlib.pyplot as plt

            for fig in figures.values():
                plt.close(fig)

    return model


def compute_training_weights(
    df: pd.DataFrame,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
    weight_background: bool = True,
) -> np.ndarray:
    """Per-row training weight: signal flat at 1.0, background via
    cross_section_weight (the same formula fetch/check.py's report plots
    use - see samples.yaml's background_xsec) rather than raw mcEventWeight,
    unless `weight_background` is False, in which case background is also
    flat at 1.0.

    These JZ samples use Pythia8's biased pT-hat sampling, so mcEventWeight's
    scale varies by orders of magnitude both between and within slices.
    Training directly on it lets a handful of outlier-weight background rows
    dominate the entire background side of the loss - confirmed against an
    actual training run: excluding the low-JZ slices (whose flat/large
    weights had been accidentally anchoring things) collapsed
    scale_pos_weight to ~1e-6 and produced a near-degenerate score
    distribution, even though background row *count* was unaffected. This is
    also why `weight_background=False` is the training-split default (see
    train.py's --weight-background flag): flat background weights let the
    BDT learn from every background process on equal footing instead of
    being dominated by whichever has the largest cross-section-weighted
    yield; the physical weighting is still applied for validation/eval.
    """
    is_background = (df[LABEL] == 0).to_numpy()
    weight = np.ones(len(df))
    if weight_background and is_background.any():
        background_rows = ak.Array({
            "dsid": df.loc[is_background, "dsid"].to_numpy(),
            "mcEventWeight": df.loc[is_background, "mcEventWeight"].to_numpy(),
        })
        weight[is_background] = cross_section_weight(background_rows, background_xsec, luminosity_fb)
    return weight


def _run_training(
    input_dir: Path,
    output_model: Path,
    apply_gev_cut: bool,
    apply_calratio_cut: bool,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
    weight_background: bool = False,
) -> tuple[xgb.Booster, dict]:
    """The actual training run - everything `train()` needs both to save
    the model and to build the report, split out so `train()` can wrap just
    this in stdout/log capture without the report-building code (which logs
    its own "written to" messages after the fact) getting captured too."""
    df = load_data(input_dir, apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut)
    background_xsec = with_sum_of_weights(background_xsec, sum_of_weights_from_fetch_output(input_dir))

    df["weight"] = compute_training_weights(
        df, background_xsec, luminosity_fb, weight_background=weight_background
    )
    df["eval_weight"] = compute_training_weights(
        df, background_xsec, luminosity_fb, weight_background=True
    )

    # Remove negative event weights
    n_before = len(df)
    df = df[(df["weight"] > 0) & (df["eval_weight"] > 0)]
    if len(df) < n_before:
        logger.info(
            "Dropped %d/%d rows with non-positive weight (XGBoost requires "
            "weight > 0)", n_before - len(df), n_before,
        )

    # train/val event split
    event_ids = df[["dsid", "runNumber", "eventNumber"]].drop_duplicates()
    train_ids = event_ids.sample(frac=1 - VAL_FRAC, random_state=RANDOM_STATE)
    val_ids = event_ids.drop(train_ids.index)

    # Filter df down to each split's events
    train_df = df.merge(train_ids, on=["dsid", "runNumber", "eventNumber"])
    val_df = df.merge(val_ids, on=["dsid", "runNumber", "eventNumber"])

    # Subsample the train split only, so it can't shrink val below VAL_FRAC
    if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(train_df):
        train_df = train_df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    logger.info(
        "%d train rows, %d val rows (background_weighted=%s for training; "
        "validation is always cross-section-weighted)",
        len(train_df), len(val_df), weight_background,
    )

    # Split features/labels/weights out of each split
    X_train, y_train, w_train = train_df[FEATURES], train_df[LABEL], train_df["weight"]
    X_val, y_val, w_val = val_df[FEATURES], val_df[LABEL], val_df["eval_weight"]

    # Build XGBoost's DMatrices
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
    dval = xgb.DMatrix(X_val, label=y_val, weight=w_val)

    # Balance signal and background via scale_pos_weight
    sum_w = w_train.groupby(y_train).sum()
    scale_pos_weight = sum_w.loc[0] / sum_w.loc[1]
    counts = y_train.value_counts()
    logger.info(
        "scale_pos_weight=%.6g (sum_w_neg=%.6g, sum_w_pos=%.6g, n_neg=%d, n_pos=%d)",
        scale_pos_weight, sum_w.loc[0], sum_w.loc[1], counts.loc[0], counts.loc[1],
    )
    params = {**PARAMS, "scale_pos_weight": scale_pos_weight}

    evals_result: dict = {}

    # Train with early stopping on val
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        verbose_eval=10,
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=EARLY_STOPPING_ROUNDS,
                metric_name=METRIC,
                data_name="val",
                maximize=(METRIC == "auc"),
                save_best=True,
            )
        ],
    )

    # Save the model
    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output_model))
    logger.info("Model saved to %s", output_model)

    report_context = {
        "evals_result": evals_result,
        "y_train": y_train.to_numpy(),
        "train_scores": model.predict(dtrain),
        "y_val": y_val.to_numpy(),
        "val_scores": model.predict(dval),
        "w_val": w_val.to_numpy(),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "scale_pos_weight": scale_pos_weight,
    }
    return model, report_context
