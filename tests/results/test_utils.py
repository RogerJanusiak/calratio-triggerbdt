import numpy as np

from calratiobdt.results.utils import WeightedCounter


def test_add_accumulates_across_multiple_calls():
    counter = WeightedCounter(n_thresholds=1)
    counter.add(np.array([1.0, 2.0]), [np.array([True, False])])
    counter.add(np.array([3.0]), [np.array([True])])

    assert counter.total_weight == 6.0
    assert counter.total_weight_sq == 1.0 + 4.0 + 9.0
    assert counter.fired_weight == [1.0 + 3.0]


def test_iadd_merging_two_counters_matches_a_single_combined_add():
    a = WeightedCounter(2)
    b = WeightedCounter(2)
    a.add(np.array([1.0, 2.0]), [np.array([True, False]), np.array([False, True])])
    b.add(np.array([3.0]), [np.array([True]), np.array([False])])

    merged = WeightedCounter(2)
    merged += a
    merged += b

    combined = WeightedCounter(2)
    combined.add(
        np.array([1.0, 2.0, 3.0]),
        [np.array([True, False, True]), np.array([False, True, False])],
    )

    assert merged.total_weight == combined.total_weight
    assert merged.total_weight_sq == combined.total_weight_sq
    assert np.array_equal(merged.fired_weight, combined.fired_weight)


def test_add_keeps_float64_totals_even_from_a_float32_weight_array():
    """A float32 weight array must not narrow the running totals to float32."""
    counter = WeightedCounter()
    counter.add(np.array([1e-10, 2e-10], dtype=np.float32), [np.array([True, False])])

    assert np.asarray(counter.total_weight).dtype == np.float64
    assert np.asarray(counter.total_weight_sq).dtype == np.float64

    huge_scale = 1e30  # representative of a signal point with tiny mcEventWeight
    with np.errstate(over="raise"):
        counter.total_weight_sq *= huge_scale**2  # must not overflow/raise


def test_efficiency_matches_hand_computed_value():
    counter = WeightedCounter(n_thresholds=1)
    counter.add(np.array([1.0, 1.0, 1.0, 1.0]), [np.array([True, True, False, False])])

    efficiency, _error = counter.efficiency()

    assert efficiency == [0.5]
