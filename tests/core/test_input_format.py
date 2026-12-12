import pytest

from calratiotriggerbdt.core.config import FetchConfig


def test_default_is_aod():
    c = FetchConfig().containers
    assert c == FetchConfig(input_format="aod").containers
    assert c.llps == "TruthParticles"


def test_aod_uses_hlt_containers():
    c = FetchConfig(input_format="AOD").containers
    assert c.jets == "HLT_AntiKt4EMTopoJets_subjesIS"
    assert c.tracks == "HLT_IDTrack_FS_FTF"


def test_jet_container_override():
    assert FetchConfig(input_format="aod", jet_container="X").containers.jets == "X"


def test_bad_format():
    with pytest.raises(ValueError):
        FetchConfig(input_format="raw")


def test_trigger_only_applies_to_aod():
    assert FetchConfig(input_format="daod").active_trigger is None
    assert FetchConfig(input_format="aod").active_trigger == "HLT_j0_L1jJ160"
    assert FetchConfig(input_format="aod", trigger=None).active_trigger is None


def test_queries_build_for_both_formats():
    from calratiotriggerbdt.fetch.query import build_query
    from calratiotriggerbdt.test.queries import get_full_query

    for fmt in ("daod", "aod"):
        for sig in (True, False):
            cfg = FetchConfig(input_format=fmt)
            assert build_query(cfg, sig) is not None
            assert get_full_query(cfg, sig) is not None


def test_missing_width_becomes_nan():
    import awkward as ak
    import numpy as np
    from calratiotriggerbdt.core.config import MISSING_JET_WIDTH
    from calratiotriggerbdt.core.processing import build_jets

    chunk = ak.Array({"jet_pt": [[40.0]], "jet_eta": [[0.1]], "jet_phi": [[0.2]],
                      "jet_timing": [[1.0]], "jet_width": [[MISSING_JET_WIDTH]], "jet_emf": [[0.1]]})
    assert np.isnan(ak.to_numpy(ak.flatten(build_jets(chunk).width))[0])


def test_daod_reads_the_offline_truth_jet_container():
    c = FetchConfig(input_format="daod").containers

    assert c.truth_jets == "AntiKt4TruthJets"
    assert c.truth_jet_source == "AntiKt4TruthJets"
    assert c.truth_jet_pt_floor < 0  # every real truth jet is kept


def test_aod_has_no_truth_jet_container_so_the_stream_is_always_empty():
    c = FetchConfig(input_format="aod").containers

    assert c.truth_jets is None
    assert c.truth_jet_source == c.jets  # nothing new is requested from the file
    assert c.truth_jet_pt_floor > 1e20  # no jet can pass, so truth_jet_pt is []
