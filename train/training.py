import glob
import logging
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

FEATURES = [
    "jet_pt", "jet_eta", "jet_timing", "jet_width", "jet_emf",
    "n_tracks", "min_track_score", "max_track_score", "mean_track_score", "min_track_dr",
]
LABEL = "signal"
VAL_FRAC = 0.2
SAMPLE_SIZE = 2_000_000
RANDOM_STATE = 42
METRIC = "auc"
NUM_BOOST_ROUND = 500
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
    apply_gev_cut: bool = False,
    apply_calratio_cut: bool = False,
) -> xgb.Booster:
    df = load_data(input_dir, apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut)

    # Weight signal to be 1.0.
    df["weight"] = np.where(df[LABEL] == 1, 1.0, df["mcEventWeight"])

    # Remove negative event weights
    n_before = len(df)
    df = df[df["weight"] > 0]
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

    logger.info("%d train rows, %d val rows", len(train_df), len(val_df))

    # Split features/labels/weights out of each split
    X_train, y_train, w_train = train_df[FEATURES], train_df[LABEL], train_df["weight"]
    X_val, y_val, w_val = val_df[FEATURES], val_df[LABEL], val_df["weight"]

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

    # Save diagnostic plots if requested
    if plot_dir is not None:
        save_plots(model, evals_result, dtrain, dval, plot_dir)

    return model


def save_plots(
    model: xgb.Booster,
    evals_result: dict,
    dtrain: xgb.DMatrix,
    dval: xgb.DMatrix,
    plot_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    train_metric = evals_result["train"][METRIC]
    val_metric = evals_result["val"][METRIC]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(train_metric, label="train")
    ax.plot(val_metric, label="val")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(METRIC)
    ax.legend()
    fig.savefig(plot_dir / f"{METRIC}_curve.png")
    plt.close(fig)

    train_scores = model.predict(dtrain)
    val_scores = model.predict(dval)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(
        train_scores,
        bins=100,
        range=(0, 1),
        histtype="step",
        linewidth=1.5,
        density=True,
        label="train",
    )
    ax.hist(
        val_scores,
        bins=100,
        range=(0, 1),
        histtype="step",
        linewidth=1.5,
        density=True,
        label="val",
    )
    ax.set_xlabel("model score")
    ax.set_ylabel("density")
    ax.legend()
    fig.savefig(plot_dir / "score_distribution.png")
    plt.close(fig)

    logger.info("Plots saved to %s", plot_dir)
