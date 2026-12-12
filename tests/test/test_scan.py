import json
from unittest.mock import patch

import awkward as ak
import numpy as np
import pytest

from calratiotriggerbdt.core.config import FetchConfig, sanitize_for_filename
from calratiotriggerbdt.core.weighting import PB_TO_FB
from calratiotriggerbdt.test.scan import _available_cpus, _dataset_weight_scale, _process_file, run_scan
from calratiotriggerbdt.test.utils import WeightedCounter


def test_dataset_weight_scale_signal_is_inverse_of_sum_of_weights():
    assert _dataset_weight_scale(True, dsid=1, raw_sum_of_weights=4.0, background_xsec={}, luminosity_fb=1.0) == 0.25


def test_dataset_weight_scale_background_matches_cross_section_weight_formula():
    background_xsec = {5: {"cross_section_pb": 2.0, "filter_efficiency": 0.5, "k_factor": 1.0}}

    scale = _dataset_weight_scale(False, dsid=5, raw_sum_of_weights=10.0, background_xsec=background_xsec, luminosity_fb=1.0)

    expected = (2.0 * PB_TO_FB * 0.5 * 1.0 * 1.0) / 10.0
    assert scale == pytest.approx(expected)


def test_dataset_weight_scale_zero_sum_of_weights_is_zero_not_a_divide_error():
    assert _dataset_weight_scale(True, dsid=1, raw_sum_of_weights=0.0, background_xsec={}, luminosity_fb=1.0) == 0.0


def test_dataset_weight_scale_raises_for_unknown_background_dsid():
    with pytest.raises(KeyError):
        _dataset_weight_scale(False, dsid=999, raw_sum_of_weights=10.0, background_xsec={}, luminosity_fb=1.0)


def test_streaming_deferred_scale_matches_single_shot_weighting():
    """Accumulating raw weight across chunks and scaling once at the end
    must equal computing the fully-normalized weight up front."""
    rng = np.random.default_rng(0)
    chunks = [
        (rng.uniform(0.5, 2.0, size=1000), rng.random(1000) < 0.3),
        (rng.uniform(0.5, 2.0, size=1500), rng.random(1500) < 0.3),
    ]
    background_xsec = {999: {"cross_section_pb": 2.0, "filter_efficiency": 0.5, "k_factor": 1.0}}

    streamed = WeightedCounter()
    raw_sum = 0.0
    for weight, fired in chunks:
        streamed.add(weight, [fired])
        raw_sum += float(weight.sum())
    scale = _dataset_weight_scale(False, 999, raw_sum, background_xsec, luminosity_fb=1.0)
    streamed.total_weight *= scale
    streamed.total_weight_sq *= scale**2
    streamed.fired_weight *= scale

    all_weight = np.concatenate([w for w, _f in chunks])
    all_fired = np.concatenate([f for _w, f in chunks])
    norm = 2.0 * PB_TO_FB * 0.5 * 1.0 * 1.0 / all_weight.sum()
    reference = WeightedCounter()
    reference.add(all_weight * norm, [all_fired])

    assert streamed.total_weight == pytest.approx(reference.total_weight)
    assert streamed.total_weight_sq == pytest.approx(reference.total_weight_sq)
    assert streamed.fired_weight == pytest.approx(reference.fired_weight)


_SCORE_CUTS = np.array([0.5, 0.8])


def _fake_rows():
    return ak.Array({
        "passedPreselection": [True, True, True],
        "mcEventWeight": np.array([1.0, 2.0, 3.0]),
        "jet_pt": [[10.0], [40.0], [20.0, 50.0]],
        "truth_jet_pt": [[12.0], [45.0], [22.0, 55.0]],
    })


def test_process_file_returns_a_raw_unscaled_partial_result():
    rows = _fake_rows()
    scored_rows = ak.with_field(rows, [[0.1], [0.9], [0.2, 0.7]], "bdt_score")
    base_result = {"passed": ak.Array([True, False, True])}

    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=iter([rows])), \
         patch("calratiotriggerbdt.test.scan.base_emulation.apply_emulation", return_value=base_result), \
         patch("calratiotriggerbdt.test.scan.veto_emulation.score", return_value=scored_rows):
        result = _process_file(
            name="0001_JZ1", dataset="mc.999999.JZ1.deriv", is_signal=False,
            file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result["is_signal"] is False
    assert result["raw_sum_of_weights"] == pytest.approx(6.0)
    # trigger fired for events 0 and 2 (weights 1 and 3) - unscaled.
    assert result["trigger_counter"].total_weight == pytest.approx(6.0)
    assert result["trigger_counter"].fired_weight[0] == pytest.approx(4.0)
    # best eligible (jet_pt>=30) bdt_score per event: -inf, 0.9, 0.7 -
    # fired at cut 0.5 for events 1 and 2 (weights 2+3=5), at cut 0.8 for
    # event 1 only (weight 2) - unscaled.
    assert list(result["veto_counter"].fired_weight) == pytest.approx([5.0, 2.0])
    from calratiotriggerbdt.test.scan import JET_PT_BINS
    assert result["jet_pt_sum_w"].shape == (len(JET_PT_BINS) - 1,)
    assert result["jet_pt_sum_w"].sum() == pytest.approx(1.0 + 2.0 + 3.0)
    assert result["jet_pt_sum_w_sq"].sum() == pytest.approx(1.0 + 4.0 + 9.0)


def _fake_signal_rows(lxy):
    rows = _fake_rows()
    rows = ak.with_field(rows, [[1.0], [0.0], [0.0, 0.0]], "jet_eta")
    rows = ak.with_field(rows, ak.zeros_like(rows.jet_pt), "jet_phi")
    for name, value in (("llp_pt", 40.0), ("llp_eta", 0.0), ("llp_phi", 0.0)):
        rows = ak.with_field(rows, [[value]] * 3, name)
    return ak.with_field(rows, [[x] for x in lxy], "llp_Lxy")


def test_process_file_signal_requires_fiducial_llp_for_a_pass():
    # Event 1's LLP decays at Lxy=500 mm, outside the 2000-3800 mm window,
    # so it only contributes to the full-trigger denominator.
    rows = _fake_signal_rows([3000.0, 500.0, 3000.0])
    rows = ak.with_field(rows, [[45.0], [40.0], [40.0, 50.0]], "jet_pt")
    kept = rows[[True, False, True]]
    scored_rows = ak.with_field(kept, [[0.95], [0.6, 0.7]], "bdt_score")
    base_result = {"passed": ak.Array([True, True]), "jet_passed": ak.Array([[True], [True, True]])}

    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=iter([rows])), \
         patch("calratiotriggerbdt.test.scan.base_emulation.apply_emulation", return_value=base_result), \
         patch("calratiotriggerbdt.test.scan.veto_emulation.score", return_value=scored_rows):
        result = _process_file(
            name="0001_sig", dataset="mc.999999.mH1000_mS100_ct1000.deriv",
            is_signal=True, file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result["raw_sum_of_weights"] == pytest.approx(6.0)  # weights 1 + 2 + 3
    assert result["trigger_counter"].fired_weight[0] == pytest.approx(3.0)
    assert list(result["veto_counter"].fired_weight) == pytest.approx([3.0, 0.0])


@pytest.mark.parametrize("flag_dtype", [bool, np.int64, np.float64])
def test_fiducial_signal_failing_preselection_is_only_in_full_denominator(flag_dtype):
    from calratiotriggerbdt.test.scan import _combine_datasets

    dataset = "mc.999999.mH1000_mS100_ct1000.deriv"
    rows = _fake_signal_rows([3000., 500., 3000.])
    rows = ak.with_field(rows, np.array([0, 1, 1], dtype=flag_dtype), "passedPreselection")
    selected = rows[[2]]
    scored = ak.with_field(selected, [[0.6, 0.95]], "bdt_score")
    base = {"passed": ak.Array([True]), "jet_passed": ak.Array([[False, True]])}
    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=[rows]), \
         patch("calratiotriggerbdt.test.scan.base_emulation.apply_emulation", return_value=base), \
         patch("calratiotriggerbdt.test.scan.veto_emulation.score", return_value=scored):
        counts = _process_file("s", dataset, True, "f", None, True, _SCORE_CUTS)
    assert (counts["inclusive_count"], counts["event_count"]) == (3, 1)
    assert counts["inclusive_weight_sq"] == 14
    for full in (True, False):
        view = _combine_datasets(FetchConfig(signal=[dataset]), _SCORE_CUTS, {"s": (dataset, True)},
                                 {"s": counts}, full_trigger=full)
        for key in ("veto_signal", "current_trigger_signal"):
            assert np.allclose(view[key].efficiency()[0], 0.5 if full else 1.0)


def test_process_file_omits_jet_pt_and_jet_weight_for_signal():
    rows = _fake_signal_rows([3000.0, 3000.0, 3000.0])
    scored_rows = ak.with_field(rows, [[0.1], [0.9], [0.2, 0.7]], "bdt_score")
    base_result = {"passed": ak.Array([True, False, True]), "jet_passed": ak.Array([[True], [False], [True, True]])}

    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=iter([rows])), \
         patch("calratiotriggerbdt.test.scan.base_emulation.apply_emulation", return_value=base_result), \
         patch("calratiotriggerbdt.test.scan.veto_emulation.score", return_value=scored_rows):
        result = _process_file(
            name="0001_mH1000_mS100_ct1000", dataset="mc.999999.mH1000_mS100_ct1000.deriv",
            is_signal=True, file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result["is_signal"] is True
    assert "jet_pt_sum_w" not in result


def test_process_file_returns_none_when_the_file_has_no_surviving_rows():
    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=iter([])):
        result = _process_file(
            name="0001_JZ1", dataset="mc.999999.JZ1.deriv", is_signal=False,
            file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result is None


def test_process_file_returns_an_error_dict_instead_of_raising():
    with patch("calratiotriggerbdt.test.scan.selected_batches", side_effect=RuntimeError("boom")):
        result = _process_file(
            name="0001_JZ1", dataset="mc.999999.JZ1.deriv", is_signal=False,
            file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result == {"error": "RuntimeError: boom"}


def test_process_file_also_catches_failures_after_the_read():
    """A failure while scoring has to come back as a value, not an exception."""
    rows = _fake_rows()

    with patch("calratiotriggerbdt.test.scan.selected_batches", return_value=iter([rows])), \
         patch("calratiotriggerbdt.test.scan.base_emulation.apply_emulation",
               side_effect=RuntimeError("model file missing")):
        result = _process_file(
            name="0001_JZ1", dataset="mc.999999.JZ1.deriv", is_signal=False,
            file="f1", entries=0, all_events=False, score_cuts=_SCORE_CUTS,
        )

    assert result == {"error": "RuntimeError: model file missing"}


def test_available_cpus_respects_a_cgroup_v2_quota():
    from unittest.mock import mock_open

    with patch("calratiotriggerbdt.test.scan.os.cpu_count", return_value=96), \
         patch("builtins.open", mock_open(read_data="3200000 100000")), \
         patch("calratiotriggerbdt.test.scan.os.sched_getaffinity", return_value=set(range(96)), create=True):
        assert _available_cpus() == 32  # not 96


def test_available_cpus_falls_back_to_cpu_count_when_quota_is_unlimited():
    from unittest.mock import mock_open

    with patch("calratiotriggerbdt.test.scan.os.cpu_count", return_value=8), \
         patch("builtins.open", mock_open(read_data="max 100000")), \
         patch("calratiotriggerbdt.test.scan.os.sched_getaffinity", return_value=set(range(8)), create=True):
        assert _available_cpus() == 8


def test_available_cpus_survives_a_machine_with_no_cgroup_files():
    with patch("calratiotriggerbdt.test.scan.os.cpu_count", return_value=10), \
         patch("builtins.open", side_effect=OSError), \
         patch("calratiotriggerbdt.test.scan.os.sched_getaffinity", return_value=set(range(10)), create=True):
        assert _available_cpus() == 10


def _stub_config(n_datasets: int) -> FetchConfig:
    cfg = FetchConfig()
    cfg.signal = [f"mc.90000{i}.mH1_mS1_ct1.deriv" for i in range(n_datasets)]
    return cfg


def test_scan_continues_after_missing_training_metadata(tmp_path):
    cfg = _stub_config(2)
    cfg.output_dir = tmp_path
    first, second = cfg.signal

    metadata = tmp_path / f"{sanitize_for_filename(second)}_n_events.json"
    metadata.write_text(json.dumps({"dataset": second, "n_events": 0, "reserved_events": []}))
    delivered = {"0001_mH1_mS1_ct1": ["unused.root"], "0002_mH1_mS1_ct1": []}
    scan = run_scan(cfg, np.array([0.5]), delivered)
    assert scan["dataset_status"] == {
        first: "Skipped due to missing training metadata",
        second: "ServiceX returned no usable files",
    }


def test_on_resume_progress_ticks_once_per_dataset_in_order():
    cfg = _stub_config(3)
    delivered = {f"000{i}_mH1_mS1_ct1": [f"f{i}"] for i in range(1, 4)}
    calls = []

    with patch("calratiotriggerbdt.test.scan.queries.dataset_name", side_effect=lambda i, t: f"000{i}_{t}"), \
         patch("calratiotriggerbdt.test.scan.heldout_files", return_value=[("f", None)]), \
         patch("calratiotriggerbdt.test.scan._run_on_process_pool", return_value=iter([])):
        run_scan(
            cfg, np.array([0.5]), delivered, all_events=True,
            on_resume_progress=lambda done, total: calls.append((done, total)),
        )

    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_on_plan_fires_before_on_dataset_for_a_fully_resumed_dataset(tmp_path):
    """A dataset resumed in full is finalized (and on_dataset called) with no
    file ever queued - if a caller only creates its progress bars inside
    on_plan, that call has to land first or on_dataset fires into nothing.
    """
    cfg = _stub_config(1)
    delivered = {"0001_mH1_mS1_ct1": ["f"]}
    order = []

    fake_result = {
        "inclusive_count": 1, "inclusive_weight_sq": 1., "is_signal": True, "raw_sum_of_weights": 1.0,
        "trigger_counter": WeightedCounter(), "veto_counter": WeightedCounter(1),
    }

    with patch("calratiotriggerbdt.test.scan.queries.dataset_name", return_value="0001_mH1_mS1_ct1"), \
         patch("calratiotriggerbdt.test.scan.heldout_files", return_value=[("f", None)]), \
         patch("calratiotriggerbdt.test.scan.checkpoint.already_done", return_value=True), \
         patch("calratiotriggerbdt.test.scan.checkpoint.read", return_value=fake_result), \
         patch("calratiotriggerbdt.test.scan._run_on_process_pool", return_value=iter([])):
        run_scan(
            cfg, np.array([0.5]), delivered, all_events=True,
            checkpoint_dir=tmp_path,
            on_plan=lambda *a: order.append("on_plan"),
            on_dataset=lambda name: order.append("on_dataset"),
        )

    assert order == ["on_plan", "on_dataset"]


def test_on_plan_reports_how_many_files_were_resumed(tmp_path):
    cfg = _stub_config(1)
    delivered = {"0001_mH1_mS1_ct1": ["f1", "f2"]}
    fake_result = {
        "inclusive_count": 1, "inclusive_weight_sq": 1., "is_signal": True, "raw_sum_of_weights": 1.0,
        "trigger_counter": WeightedCounter(), "veto_counter": WeightedCounter(1),
    }
    seen = {}

    def fake_done(checkpoint_dir, name, file):
        return file == "f1"  # only one of the two already scored

    with patch("calratiotriggerbdt.test.scan.queries.dataset_name", return_value="0001_mH1_mS1_ct1"), \
         patch("calratiotriggerbdt.test.scan.heldout_files",
               return_value=[("f1", None), ("f2", None)]), \
         patch("calratiotriggerbdt.test.scan.checkpoint.already_done", side_effect=fake_done), \
         patch("calratiotriggerbdt.test.scan.checkpoint.read", return_value=fake_result), \
         patch("calratiotriggerbdt.test.scan._run_on_process_pool", return_value=iter([("0001_mH1_mS1_ct1", fake_result)])):
        run_scan(
            cfg, np.array([0.5]), delivered, all_events=True,
            checkpoint_dir=tmp_path,
            on_plan=lambda total_files, total_datasets, resumed: seen.update(
                total_files=total_files, total_datasets=total_datasets, resumed=resumed),
        )

    assert seen == {"total_files": 1, "total_datasets": 1, "resumed": 1}


def test_both_background_denominators_from_inclusive_checkpoints(tmp_path):
    from calratiotriggerbdt.test import checkpoint
    from calratiotriggerbdt.test.scan import JET_PT_BINS

    datasets = ["mc.801166.JZ1.deriv", "mc.801167.JZ2.deriv"]
    config = FetchConfig(
        background=datasets,
        background_xsec={
            801166: {"cross_section_pb": 100., "filter_efficiency": 1.},
            801167: {"cross_section_pb": 1., "filter_efficiency": 1.},
        },
    )
    delivered = {}
    for index, dataset in enumerate(datasets, 1):
        name = f"000{index}_JZ{index}"
        delivered[name] = ["cached.root"]
        counter = WeightedCounter()
        counter.add(np.ones(100), [np.arange(100) < (1 if index == 1 else 10)])
        inclusive = 100000 if index == 1 else 1000
        checkpoint.write(tmp_path, name, dataset, "cached.root", {
            "is_signal": False, "raw_sum_of_weights": inclusive,
            "inclusive_count": inclusive, "inclusive_weight_sq": inclusive, "event_count": 100,
            "trigger_counter": counter, "veto_counter": counter,
            "jet_pt_sum_w": np.zeros(len(JET_PT_BINS) - 1),
            "jet_pt_sum_w_sq": np.zeros(len(JET_PT_BINS) - 1),
        })
    with patch("calratiotriggerbdt.test.scan.heldout_files", return_value=[("cached.root", None)]), \
         patch("calratiotriggerbdt.test.queries.deliver_all") as deliver:
        scan = run_scan(config, np.array([0.5]), delivered, checkpoint_dir=tmp_path)
    deliver.assert_not_called()
    for key in ("current_trigger_background", "veto_background"):
        assert scan[key].efficiency()[0][0] == pytest.approx(11 / 200)
        assert scan["full_trigger"][key].efficiency()[0][0] == pytest.approx(11 / 101000)
    for counter in scan["background_without_jz1"]:
        assert counter.efficiency()[0][0] == pytest.approx(0.1)
    for counter in scan["full_trigger"]["background_without_jz1"]:
        assert counter.efficiency()[0][0] == pytest.approx(0.01)


def test_roc_selector_pairs_each_dataset_with_the_opposite_aggregate(tmp_path):
    from calratiotriggerbdt.test import report

    signal, background, one_signal, one_background = [WeightedCounter(2) for _ in range(4)]
    current_signal, current_background, base_s, base_b = [WeightedCounter(1) for _ in range(4)]
    for counter in (signal, background, one_signal, one_background, current_signal, current_background, base_s, base_b):
        counter.total_weight = counter.total_weight_sq = 4
        counter.fired_weight[:] = 1

    sig, bg, missing = "mc.mH125_mS55_ct1", "mc.801166.JZ1", "mc.801167.JZ2"
    scan = dict(veto_signal=signal, veto_background=background,
                current_trigger_signal=current_signal, current_trigger_background=current_background,
                signal_datasets=[sig], dataset_status={sig: "Scored", bg: "Scored", missing: "No held-out events"},
                per_dataset={sig: (True, base_s, one_signal), bg: (False, base_b, one_background)},
                preselection_trigger=None, all_events=True,
                fiducial=dict(lxy_min=0, lxy_max=1, pt_min=0, abs_eta_max=1, matched_jet_delta_r=0.4))
    scan["full_trigger"] = scan.copy()
    scan["background_without_jz1"] = (one_background, base_b)
    full_without_jz1 = WeightedCounter(2), WeightedCounter()
    for counter in full_without_jz1:
        counter.total_weight = counter.total_weight_sq = 8
        counter.fired_weight[:] = 1
    scan["full_trigger"]["background_without_jz1"] = full_without_jz1
    path = tmp_path / "results.html"
    with patch.object(report, "build_roc_figure", wraps=report.build_roc_figure) as plot:
        report.render_report(scan, path)

    pairs = [call.args[:4] for call in plot.call_args_list]
    assert pairs[:2] == [(signal, background, current_signal, current_background)] * 2
    assert pairs[2] == (signal, full_without_jz1[0], current_signal, full_without_jz1[1])
    assert pairs[3] == (signal, one_background, current_signal, base_b)
    assert pairs[4:6] == [(one_signal, background, base_s, current_background)] * 2
    assert pairs[6:] == [(signal, one_background, current_signal, base_b)] * 2
    document = path.read_text()
    assert document.count("<option ") == 5
    assert document.count("data:image/png;base64,") == 8
    assert document.count('alt="Full trigger ROC"') == 4
    assert ">All datasets except JZ1</option>" in document
    assert '<div data-roc-panel="0">' in document
    assert document.count(' hidden><p>') == 4
    assert "No held-out events" in document
    assert "Per-dataset results" not in document


def test_veto_score_uses_vector_pt_and_eta_properties():
    from unittest.mock import Mock
    from calratiotriggerbdt.test.veto_emulation import score
    from tests.fetch.test_processing import load_tiny_track_model, make_full_chunk

    jets = make_full_chunk(is_signal=False)
    model = Mock()
    model.predict.return_value = np.array([0.8, 0.2])
    with patch("calratiotriggerbdt.test.veto_emulation.load_models", return_value=(load_tiny_track_model(), model)):
        scored = score(jets)
    matrix = model.predict.call_args.args[0]
    assert matrix.feature_names[:2] == ["jet_pt", "jet_eta"]
    np.testing.assert_allclose(matrix.get_data().toarray()[:, :2], [[50., 0.], [5., 0.]])
    np.testing.assert_allclose(scored.bdt_score.to_list(), [[0.8, 0.2]])
