import json

import awkward as ak
import pytest

from calratiotriggerbdt.core.weighting import cross_section_weight, sum_of_weights_from_fetch_output, with_sum_of_weights


def test_cross_section_weight_applies_per_dsid_normalization():
    rows = ak.Array({"dsid": [1, 1, 2], "mcEventWeight": [2.0, 3.0, 5.0]})
    background_xsec = {
        1: {"cross_section_pb": 0.01, "filter_efficiency": 0.5, "k_factor": 1.0, "sum_of_weights": 10.0},
        2: {"cross_section_pb": 0.02, "filter_efficiency": 1.0, "k_factor": 2.0, "sum_of_weights": 20.0},
    }

    weight = cross_section_weight(rows, background_xsec, luminosity_fb=1.0)

    # dsid 1: mcEventWeight * (0.01 * 1000 * 0.5 * 1.0) / 10.0 = mcEventWeight * 0.5
    # dsid 2: mcEventWeight * (0.02 * 1000 * 1.0 * 2.0) / 20.0 = mcEventWeight * 2.0
    assert weight.tolist() == pytest.approx([1.0, 1.5, 10.0])


def test_cross_section_weight_scales_linearly_with_luminosity():
    rows = ak.Array({"dsid": [1], "mcEventWeight": [1.0]})
    background_xsec = {
        1: {"cross_section_pb": 0.001, "filter_efficiency": 1.0, "k_factor": 1.0, "sum_of_weights": 1.0},
    }

    weight = cross_section_weight(rows, background_xsec, luminosity_fb=5.0)

    assert weight.tolist() == pytest.approx([5.0])


def test_cross_section_weight_raises_for_unknown_dsid():
    rows = ak.Array({"dsid": [42], "mcEventWeight": [1.0]})

    with pytest.raises(KeyError):
        cross_section_weight(rows, background_xsec={}, luminosity_fb=1.0)


def test_cross_section_weight_raises_when_sum_of_weights_not_filled_in():
    rows = ak.Array({"dsid": [1], "mcEventWeight": [1.0]})
    background_xsec = {1: {"cross_section_pb": 0.001, "filter_efficiency": 1.0, "k_factor": 1.0}}

    with pytest.raises(KeyError, match="sum_of_weights"):
        cross_section_weight(rows, background_xsec, luminosity_fb=1.0)


def test_with_sum_of_weights_fills_runtime_sums_without_mutating_config():
    background_xsec = {1: {"cross_section_pb": 0.01}, 2: {"cross_section_pb": 0.02}}

    filled = with_sum_of_weights(background_xsec, {1: 0.25})

    assert filled[1] == {"cross_section_pb": 0.01, "sum_of_weights": 0.25}
    assert "sum_of_weights" not in filled[2]
    assert "sum_of_weights" not in background_xsec[1]


def test_sum_of_weights_from_fetch_output_sums_sidecars_per_dsid(tmp_path):
    for name, dsid, total in [("a", 1, 0.5), ("b", 1, 0.25), ("c", 2, 3.0)]:
        (tmp_path / f"{name}_n_events.json").write_text(json.dumps({"dsid": dsid, "sum_weight_total": total}))

    assert sum_of_weights_from_fetch_output(tmp_path) == {1: 0.75, 2: 3.0}
