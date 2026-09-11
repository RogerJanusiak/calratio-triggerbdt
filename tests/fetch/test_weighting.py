import awkward as ak
import pytest

from fetch.weighting import cross_section_weight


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
