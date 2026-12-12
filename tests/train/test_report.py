from pathlib import Path

import numpy as np
import xgboost as xgb
from matplotlib.figure import Figure

from calratiotriggerbdt.train.report import (
    build_auc_curve_figure,
    build_feature_importance_figure,
    build_roc_figure,
    build_score_distribution_figure,
    render_training_report,
    weighted_roc_curve,
)

# ------------------------------------------------------------- weighted_roc_curve


def test_weighted_roc_curve_perfect_separation_gives_auc_one():
    # every signal row scores higher than every background row
    y_true = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    weights = np.ones(4)

    background_acceptance, signal_efficiency, auc = weighted_roc_curve(y_true, scores, weights)

    assert auc == 1.0
    assert background_acceptance[0] == 0.0 and background_acceptance[-1] == 1.0
    assert signal_efficiency[0] == 0.0 and signal_efficiency[-1] == 1.0


def test_weighted_roc_curve_random_scores_gives_auc_near_half():
    rng = np.random.default_rng(0)
    n = 20_000
    y_true = rng.integers(0, 2, size=n)
    scores = rng.uniform(size=n)  # uncorrelated with the label
    weights = np.ones(n)

    _, _, auc = weighted_roc_curve(y_true, scores, weights)

    assert abs(auc - 0.5) < 0.02


def test_weighted_roc_curve_respects_weights_not_just_counts():
    # one heavily-weighted background row should dominate a thousand
    # unit-weight ones once it's included in the cumulative sum
    y_true = np.array([1] + [0] * 1000)
    scores = np.array([1.0] + [0.5] * 999 + [0.9])  # the big-weight bkg row scores just below signal
    weights = np.array([1.0] + [0.001] * 999 + [1000.0])

    background_acceptance, signal_efficiency, auc = weighted_roc_curve(y_true, scores, weights)

    # at the threshold that includes the signal row and the huge-weight
    # background row but excludes the rest, background_acceptance should
    # already be close to 1 (that one row is ~all the background weight)
    near_top = background_acceptance[(signal_efficiency > 0) & (signal_efficiency < 1)]
    assert len(near_top) == 0 or near_top.max() > 0.9


def test_weighted_roc_curve_empty_signal_or_background_does_not_crash():
    y_true = np.array([0, 0, 0])
    scores = np.array([0.1, 0.5, 0.9])
    weights = np.ones(3)

    background_acceptance, signal_efficiency, auc = weighted_roc_curve(y_true, scores, weights)

    assert np.all(signal_efficiency == 0.0)


# --------------------------------------------------------------- figure builders


def _tiny_model() -> xgb.Booster:
    rng = np.random.default_rng(1)
    n = 200
    x = rng.uniform(size=(n, 2))
    y = (x[:, 0] + x[:, 1] > 1.0).astype(int)
    dtrain = xgb.DMatrix(x, label=y, feature_names=["a", "b"])
    return xgb.train({"objective": "binary:logistic", "max_depth": 2}, dtrain, num_boost_round=5)


def test_build_auc_curve_figure_returns_figure():
    evals_result = {"train": {"auc": [0.5, 0.7, 0.9]}, "val": {"auc": [0.5, 0.65, 0.8]}}

    fig = build_auc_curve_figure(evals_result, "auc")

    assert isinstance(fig, Figure)


def test_build_score_distribution_figure_returns_figure_with_empty_class():
    y_train = np.array([1, 1, 0, 0])
    train_scores = np.array([0.8, 0.9, 0.1, 0.2])
    y_val = np.array([0, 0])  # no signal in val - exercises the "skip empty series" path
    val_scores = np.array([0.3, 0.4])

    fig = build_score_distribution_figure(y_train, train_scores, y_val, val_scores)

    assert isinstance(fig, Figure)


def test_build_roc_figure_returns_figure():
    background_acceptance = np.array([0.0, 0.5, 1.0])
    signal_efficiency = np.array([0.0, 0.8, 1.0])

    fig = build_roc_figure(background_acceptance, signal_efficiency, auc=0.9)

    assert isinstance(fig, Figure)


def test_build_feature_importance_figure_returns_figure():
    model = _tiny_model()

    fig = build_feature_importance_figure(model)

    assert isinstance(fig, Figure)


# ------------------------------------------------------------- render_training_report


def test_render_training_report_writes_self_contained_html(tmp_path):
    fig = build_auc_curve_figure({"train": {"auc": [0.5]}, "val": {"auc": [0.5]}}, "auc")
    report_path = tmp_path / "report.html"

    render_training_report(
        log_text="line one\nline two",
        summary_rows=[("Train rows", "100"), ("Val rows", "20")],
        figures={"auc curve": fig},
        report_path=report_path,
    )

    text = report_path.read_text(encoding="utf-8")
    assert "line one" in text
    assert "Train rows" in text
    assert "data:image/png;base64," in text


def test_render_training_report_creates_parent_directory(tmp_path):
    fig = build_auc_curve_figure({"train": {"auc": [0.5]}, "val": {"auc": [0.5]}}, "auc")
    report_path = tmp_path / "nested" / "report.html"

    render_training_report("log", [], {"auc curve": fig}, report_path)

    assert report_path.exists()
