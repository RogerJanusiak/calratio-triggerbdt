import numpy as np
import pytest

from calratiotriggerbdt.test import checkpoint
from calratiotriggerbdt.test.utils import WeightedCounter


def _result(is_signal=False, raw_sum=3.0):
    trigger = WeightedCounter()
    trigger.add(np.array([1.0, 2.0]), [np.array([True, False])])
    veto = WeightedCounter(2)
    veto.add(np.array([1.0, 2.0]), [np.array([True, True]), np.array([False, True])])
    result = {
        "is_signal": is_signal,
        "raw_sum_of_weights": raw_sum,
        "inclusive_count": 3, "inclusive_weight_sq": 6.,
        "trigger_counter": trigger,
        "veto_counter": veto,
    }
    if not is_signal:
        # the binned spectrum, which is all the figure ever needs
        result["jet_pt_sum_w"] = np.arange(100, dtype=float)
        result["jet_pt_sum_w_sq"] = np.arange(100, dtype=float) ** 2
    return result


def test_round_trip_preserves_every_number_the_totals_depend_on(tmp_path):
    original = _result()
    checkpoint.write(tmp_path, "0001_JZ1", "mc.999.JZ1.deriv", "/data/f1.root", original)

    restored = checkpoint.read(checkpoint.path_for(tmp_path, "0001_JZ1", "/data/f1.root"))

    assert restored["is_signal"] == original["is_signal"]
    assert restored["raw_sum_of_weights"] == pytest.approx(original["raw_sum_of_weights"])
    for key in ("trigger_counter", "veto_counter"):
        assert restored[key].total_weight == pytest.approx(original[key].total_weight)
        assert restored[key].total_weight_sq == pytest.approx(original[key].total_weight_sq)
        assert restored[key].fired_weight == pytest.approx(original[key].fired_weight)
    assert restored["jet_pt_sum_w"] == pytest.approx(original["jet_pt_sum_w"])
    assert restored["jet_pt_sum_w_sq"] == pytest.approx(original["jet_pt_sum_w_sq"])


def test_signal_round_trip_has_no_jet_arrays(tmp_path):
    checkpoint.write(tmp_path, "0002_sig", "mc.999.mH1_mS1_ct1.deriv", "/data/f2.root",
                     _result(is_signal=True))

    restored = checkpoint.read(checkpoint.path_for(tmp_path, "0002_sig", "/data/f2.root"))

    assert restored["is_signal"] is True
    assert "jet_pt_sum_w" not in restored


def test_a_file_with_no_rows_is_still_recorded_so_it_is_not_rescored(tmp_path):
    checkpoint.write(tmp_path, "0001_JZ1", "mc.999.JZ1.deriv", "/data/empty.root", None)

    assert checkpoint.already_done(tmp_path, "0001_JZ1", "/data/empty.root")
    assert checkpoint.read(checkpoint.path_for(tmp_path, "0001_JZ1", "/data/empty.root")) is None


def test_files_sharing_a_basename_do_not_collide(tmp_path):
    a, b = "/data/runA/chunk.root", "/data/runB/chunk.root"
    checkpoint.write(tmp_path, "0001_JZ1", "ds", a, _result(raw_sum=1.0))
    checkpoint.write(tmp_path, "0001_JZ1", "ds", b, _result(raw_sum=2.0))

    pa = checkpoint.path_for(tmp_path, "0001_JZ1", a)
    pb = checkpoint.path_for(tmp_path, "0001_JZ1", b)
    assert pa != pb
    assert checkpoint.read(pa)["raw_sum_of_weights"] == pytest.approx(1.0)
    assert checkpoint.read(pb)["raw_sum_of_weights"] == pytest.approx(2.0)


def test_same_basename_in_different_datasets_stays_separate(tmp_path):
    checkpoint.write(tmp_path, "0001_JZ1", "ds1", "/data/chunk.root", _result(raw_sum=1.0))
    checkpoint.write(tmp_path, "0002_JZ2", "ds2", "/data/chunk.root", _result(raw_sum=5.0))

    assert checkpoint.read(checkpoint.path_for(tmp_path, "0001_JZ1", "/data/chunk.root"))[
        "raw_sum_of_weights"] == pytest.approx(1.0)
    assert checkpoint.read(checkpoint.path_for(tmp_path, "0002_JZ2", "/data/chunk.root"))[
        "raw_sum_of_weights"] == pytest.approx(5.0)


def test_write_leaves_no_temp_file_behind(tmp_path):
    checkpoint.write(tmp_path, "0001_JZ1", "ds", "/data/f1.root", _result())

    leftovers = [p.name for p in (tmp_path / "0001_JZ1").iterdir() if ".tmp" in p.name]
    assert leftovers == []


def _manifest(**over):
    base = dict(score_cuts=np.array([0.5, 0.9]), all_events=True,
                veto_model="veto.json", jet_pt_cut=30)
    base.update(over)
    return checkpoint.manifest_for(**base)


def test_manifest_is_written_on_first_use_then_accepted(tmp_path):
    checkpoint.check_manifest(tmp_path, _manifest())
    checkpoint.check_manifest(tmp_path, _manifest())  # must not raise

    assert (tmp_path / checkpoint.MANIFEST_NAME).exists()


@pytest.mark.parametrize("change", [
    {"score_cuts": np.array([0.1, 0.2])},
    {"all_events": False},
    {"veto_model": "other.json"},
    {"jet_pt_cut": 40},
])
def test_resuming_with_different_settings_is_refused(tmp_path, change):
    checkpoint.check_manifest(tmp_path, _manifest())

    with pytest.raises(checkpoint.ManifestMismatch):
        checkpoint.check_manifest(tmp_path, _manifest(**change))


def test_jet_pt_bins_span_beyond_any_plausible_jet():
    from calratiotriggerbdt.test.scan import JET_PT_BINS

    assert JET_PT_BINS[0] < 30.0        # below the query's jet pt cut
    assert JET_PT_BINS[-1] >= 10_000.0  # above any LHC jet
    # log-spaced, so bin width is constant in log space
    widths = np.diff(np.log10(JET_PT_BINS))
    assert np.allclose(widths, widths[0])


def test_plot_crops_empty_bins_so_axes_hug_the_data():
    import matplotlib
    matplotlib.use("Agg")
    from calratiotriggerbdt.core.report import build_prebinned_background_pt_figure
    from calratiotriggerbdt.test.scan import JET_PT_BINS

    # populate only 100-500 GeV, leaving the fixed range empty either side
    counts = np.zeros(len(JET_PT_BINS) - 1)
    inside = (JET_PT_BINS[:-1] >= 100) & (JET_PT_BINS[:-1] <= 500)
    counts[inside] = 5.0
    fig = build_prebinned_background_pt_figure(
        {"JZ1": (JET_PT_BINS, counts, counts)}, x_log=True, y_log=True)

    low, high = fig.axes[0].get_xlim()
    assert 90 < low < 110, low     # not the 20 GeV bin edge
    assert 480 < high < 560, high  # not the 10 TeV bin edge


def test_quiet_jz_slices_are_not_clipped_off_the_log_axis():
    """Every JZ slice above JZ1 should still be visible on the log y-axis,
    not autoscaled off the bottom of the plot."""
    import matplotlib
    matplotlib.use("Agg")
    from calratiotriggerbdt.core.report import build_prebinned_background_pt_figure

    bins = np.logspace(np.log10(20), np.log10(5000), 101)
    centers = 0.5 * (bins[:-1] + bins[1:])
    hist_by_tag = {}
    for i in range(9):
        inside = (centers >= 30 * 2.0**i) & (centers < 30 * 2.0**(i + 1))
        counts = np.where(inside, 10.0 ** (13 - 1.6 * i), 0.0)
        hist_by_tag[f"JZ{i}"] = (bins, counts, counts**2 * 1e-6)

    fig = build_prebinned_background_pt_figure(hist_by_tag, x_log=True, y_log=True)
    floor = fig.axes[0].get_ylim()[0]

    for tag, (_edges, counts, _sq) in hist_by_tag.items():
        if (counts > 0).any():
            assert counts[counts > 0].max() >= floor, f"{tag} is clipped below the y-axis"
