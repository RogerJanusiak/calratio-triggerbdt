from unittest.mock import patch

import numpy as np

from calratiotriggerbdt.core.config import FetchConfig
import calratiotriggerbdt.test.queries as queries


def test_legacy_scoring_files_use_fallback_only_for_missing_efficiencies(tmp_path):
    import uproot

    output = tmp_path / "weights.root"
    with uproot.recreate(output) as handle:
        tree = handle.mktree("atlas_xaod_tree", {"weight": "float64", "passed": "bool"})
        tree.extend({"weight": np.array([3., 2., -1.]), "passed": np.array([True, False, True])})
    cfg = FetchConfig(background=["user.test:known", "user.test:unknown"], results_preselection_efficiencies={"user.test:known": 0.1})
    legacy = tmp_path / "selected_only.root"
    with uproot.recreate(legacy) as handle:
        handle.mktree("atlas_xaod_tree", {"mcEventWeight": "float64"})
    scoring_files = dict.fromkeys(cfg.background, [legacy])
    with patch.object(queries, "deliver_all", return_value={"preselection_1": [output]}) as deliver:
        assert queries.background_preselection_efficiencies(cfg, scoring_files) == {"user.test:known": 0.1, "user.test:unknown": 0.5}
    samples, _ = deliver.call_args.args
    assert [s.Dataset.dataset for s in samples] == ["user.test:unknown"]
    selection = samples[0].Query.generate_selection_string()
    for expected in (cfg.active_trigger, cfg.containers.jets, "mcEventWeight", "tdt_jet_passed", "30.0"):
        assert expected in selection
    assert deliver.call_args.kwargs["fail_if_incomplete"]
