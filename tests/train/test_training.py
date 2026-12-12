import pandas as pd
import pytest

from calratiotriggerbdt.core.processing import LABEL
from calratiotriggerbdt.train.training import compute_training_weights

BACKGROUND_XSEC = {
    1: {"cross_section_pb": 0.01, "filter_efficiency": 0.5, "k_factor": 1.0, "sum_of_weights": 10.0},
    2: {"cross_section_pb": 0.02, "filter_efficiency": 1.0, "k_factor": 2.0, "sum_of_weights": 20.0},
}


def test_compute_training_weights_weights_signal_flat_at_one():
    df = pd.DataFrame({
        "dsid": [999, 999],
        "mcEventWeight": [1.5, 2.0],
        LABEL: [1, 1],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight.tolist() == [1.0, 1.0]


def test_compute_training_weights_applies_cross_section_weight_to_background():
    df = pd.DataFrame({
        "dsid": [1, 1, 2],
        "mcEventWeight": [2.0, 3.0, 5.0],
        LABEL: [0, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC, luminosity_fb=1.0)

    # dsid 1: mcEventWeight * (0.01 * 1000 * 0.5 * 1.0) / 10.0 = mcEventWeight * 0.5
    # dsid 2: mcEventWeight * (0.02 * 1000 * 1.0 * 2.0) / 20.0 = mcEventWeight * 2.0
    assert weight.tolist() == pytest.approx([1.0, 1.5, 10.0])


def test_compute_training_weights_mixed_signal_and_background():
    df = pd.DataFrame({
        "dsid": [1, 999],
        "mcEventWeight": [2.0, 7.0],
        LABEL: [0, 1],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight.tolist() == pytest.approx([1.0, 1.0])  # dsid 1 -> 2.0*0.5; signal always 1.0


def test_compute_training_weights_no_background_rows_skips_cross_section_lookup():
    """Regression guard: an all-signal df must not raise even though none of
    its dsids are in background_xsec - the background branch has to be
    skipped entirely, not attempted and caught."""
    df = pd.DataFrame({
        "dsid": [999, 999],
        "mcEventWeight": [1.0, 1.0],
        LABEL: [1, 1],
    })

    weight = compute_training_weights(df, background_xsec={})

    assert weight.tolist() == [1.0, 1.0]


def test_compute_training_weights_weight_background_false_flattens_background():
    df = pd.DataFrame({
        "dsid": [1, 1, 2],
        "mcEventWeight": [2.0, 3.0, 5.0],
        LABEL: [0, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC, weight_background=False)

    assert weight.tolist() == [1.0, 1.0, 1.0]


def test_compute_training_weights_weight_background_false_skips_xsec_lookup():
    """With weight_background=False, a background dsid missing from
    background_xsec must not raise - the cross-section lookup should be
    skipped entirely, not attempted and caught."""
    df = pd.DataFrame({
        "dsid": [42],
        "mcEventWeight": [1.0],
        LABEL: [0],
    })

    weight = compute_training_weights(df, background_xsec={}, weight_background=False)

    assert weight.tolist() == [1.0]


def test_compute_training_weights_raises_for_background_dsid_missing_from_xsec():
    df = pd.DataFrame({
        "dsid": [42],
        "mcEventWeight": [1.0],
        LABEL: [0],
    })

    with pytest.raises(KeyError):
        compute_training_weights(df, background_xsec={})


def test_compute_training_weights_signal_dataset_background_rows_stay_flat():
    # Jets near non-fiducial LLPs: label 0, but from a signal dataset with no xsec.
    df = pd.DataFrame({
        "dsid": [999, 999, 1],
        "is_signal": [1, 1, 0],
        "mcEventWeight": [1.5, 2.0, 1.0],
        LABEL: [1, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight[:2].tolist() == [1.0, 1.0]
    assert weight[2] == pytest.approx(1.0 * 0.01 * 1000 * 0.5 / 10.0)
