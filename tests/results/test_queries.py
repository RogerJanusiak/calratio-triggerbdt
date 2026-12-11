from unittest.mock import MagicMock, patch

import awkward as ak
import numpy as np

from core.config import FetchConfig
import results.queries as queries


def _fake_chunks():
    """Three files' worth of events, tagged by mcEventWeight = event_idx, so
    the windowing behavior can be checked by inspecting min/max weight."""
    return [
        ak.Array({"mcEventWeight": np.arange(0, 6000, dtype=float)}),
        ak.Array({"mcEventWeight": np.arange(6000, 12000, dtype=float)}),
        ak.Array({"mcEventWeight": np.arange(12000, 25000, dtype=float)}),
    ]


def test_iter_windowed_chunks_default_keeps_only_the_held_out_test_window():
    with patch("results.queries.iter_chunks", return_value=iter(_fake_chunks())):
        chunks = [
            rows
            for _file_number, rows in queries.iter_windowed_chunks(
                ["f1", "f2", "f3"], FetchConfig(), "ds", all_events=False
            )
        ]
    combined = ak.concatenate(chunks)

    assert len(combined) == queries.TEST_EVENT_STOP - queries.TEST_EVENT_START
    assert ak.min(combined["mcEventWeight"]) == queries.TEST_EVENT_START
    assert ak.max(combined["mcEventWeight"]) == queries.TEST_EVENT_STOP - 1


def test_iter_windowed_chunks_all_events_keeps_everything_from_the_start_onward():
    with patch("results.queries.iter_chunks", return_value=iter(_fake_chunks())):
        chunks = [
            rows
            for _file_number, rows in queries.iter_windowed_chunks(
                ["f1", "f2", "f3"], FetchConfig(), "ds", all_events=True
            )
        ]
    combined = ak.concatenate(chunks)

    assert len(combined) == 25000 - queries.TEST_EVENT_START
    assert ak.min(combined["mcEventWeight"]) == queries.TEST_EVENT_START
    assert ak.max(combined["mcEventWeight"]) == 24999


def test_iter_windowed_chunks_never_yields_more_than_one_files_rows_at_a_time():
    """The whole point of streaming: no chunk should ever combine rows from
    more than one underlying file."""
    with patch("results.queries.iter_chunks", return_value=iter(_fake_chunks())):
        chunks = [
            rows
            for _file_number, rows in queries.iter_windowed_chunks(
                ["f1", "f2", "f3"], FetchConfig(), "ds", all_events=True
            )
        ]
    assert len(chunks) <= 3
    for chunk in chunks:
        assert len(chunk) <= 13000  # the largest single fake file


def test_iter_windowed_chunks_file_number_is_monotonic_and_ends_at_file_count():
    """file_number should count every file iter_chunks opens, even ones
    whose rows get filtered out entirely by the window - so a progress bar
    tracking it against len(files) always reaches completion accurately."""
    chunks = [
        # exactly TEST_EVENT_START events, so this whole file's event_idx
        # range (0..9999) is entirely before the window - none of it yielded
        ak.Array({"mcEventWeight": np.arange(0, queries.TEST_EVENT_START, dtype=float)}),
        ak.Array({"mcEventWeight": np.arange(0, 10, dtype=float)}),  # event_idx 10000..10009
    ]
    with patch("results.queries.iter_chunks", return_value=iter(chunks)):
        file_numbers = [
            file_number
            for file_number, _rows in queries.iter_windowed_chunks(
                ["f1", "f2"], FetchConfig(), "ds", all_events=False
            )
        ]
    assert file_numbers == [2]  # file 1 never yielded (filtered out), but counted


def test_read_dataset_rows_matches_concatenated_iter_windowed_chunks():
    with patch("results.queries.iter_chunks", return_value=iter(_fake_chunks())):
        rows = queries.read_dataset_rows(["f1", "f2", "f3"], FetchConfig(), "ds", all_events=False)

    assert len(rows) == queries.TEST_EVENT_STOP - queries.TEST_EVENT_START


def test_read_dataset_rows_returns_none_when_nothing_falls_in_the_window():
    tiny_chunks = [ak.Array({"mcEventWeight": np.arange(0, 100, dtype=float)})]
    with patch("results.queries.iter_chunks", return_value=iter(tiny_chunks)):
        rows = queries.read_dataset_rows(["f1"], FetchConfig(), "ds", all_events=False)

    assert rows is None


_FILE_LENGTHS = {"f1": 6000, "f2": 6000, "f3": 13000}  # matches _fake_chunks' event counts


def _fake_file_num_entries(file):
    return _FILE_LENGTHS[file]


def test_iter_windowed_files_default_keeps_only_files_overlapping_the_window():
    with patch("results.queries.file_num_entries", side_effect=_fake_file_num_entries):
        jobs = list(queries.iter_windowed_files(["f1", "f2", "f3"], all_events=False))

    # f1 (event_idx 0..5999) is entirely before TEST_EVENT_START (10000) -
    # skipped. f2 (6000..11999) and f3 (12000..24999) both overlap.
    assert [file for _n, file, _offset, _total in jobs] == ["f2", "f3"]
    assert [offset for _n, _file, offset, _total in jobs] == [6000, 12000]


def test_iter_windowed_files_all_events_keeps_everything_from_the_start_onward():
    with patch("results.queries.file_num_entries", side_effect=_fake_file_num_entries):
        jobs = list(queries.iter_windowed_files(["f1", "f2", "f3"], all_events=True))

    assert [file for _n, file, _offset, _total in jobs] == ["f2", "f3"]


def test_iter_windowed_files_stops_opening_files_once_past_the_window_start():
    """Once the running offset passes TEST_EVENT_START, every later file is
    wholly inside the window and none of them should be opened."""
    files = [f"f{i}" for i in range(50)]
    lengths = {f: 6000 for f in files}  # boundary (10000) lands inside f1
    opened = []

    def lookup(file):
        opened.append(file)
        return lengths[file]

    with patch("results.queries.file_num_entries", side_effect=lookup):
        jobs = list(queries.iter_windowed_files(files, all_events=True))

    assert opened == ["f0", "f1"]  # not all 50
    # ...but every file from f1 on is still scored, offsets and all
    assert [file for _n, file, _offset, _total in jobs] == files[1:]
    # the un-opened ones carry a sentinel offset that read_windowed_file
    # turns into the same all-True mask
    assert all(offset >= queries.TEST_EVENT_START for _n, _file, offset, _total in jobs[1:])


def test_iter_windowed_files_windowed_stops_opening_once_window_is_covered():
    files = [f"f{i}" for i in range(50)]
    opened = []

    def lookup(file):
        opened.append(file)
        return 6000

    with patch("results.queries.file_num_entries", side_effect=lookup):
        jobs = list(queries.iter_windowed_files(files, all_events=False))

    # f0: 0..5999 (before), f1: 6000..11999, f2: 12000..17999,
    # f3: 18000..23999 covers TEST_EVENT_STOP (20000) - stop there.
    assert opened == ["f0", "f1", "f2", "f3"]
    assert [file for _n, file, _offset, _total in jobs] == ["f1", "f2", "f3"]


def test_iter_windowed_files_sentinel_offset_matches_a_real_offset_for_all_events():
    """A skipped-open file's sentinel offset has to produce the same rows a
    real cumulative offset would, or the short-circuit would silently change
    which events get scored."""
    chunk = ak.Array({"mcEventWeight": np.arange(0, 500, dtype=float)})

    with patch("results.queries.uproot") as mock_uproot:
        handle = mock_uproot.open.return_value.__enter__.return_value
        handle.__getitem__.return_value.arrays.return_value = chunk
        via_sentinel = queries.read_windowed_file("f", queries.TEST_EVENT_START, all_events=True)
        via_real_offset = queries.read_windowed_file("f", 987_654, all_events=True)

    assert len(via_sentinel) == len(via_real_offset) == 500
    assert ak.all(via_sentinel["mcEventWeight"] == via_real_offset["mcEventWeight"])


def test_iter_windowed_files_skips_files_entirely_past_the_window():
    lengths = {"f1": 25000, "f2": 5000}  # f1: 0..24999 (covers the window), f2: 25000..29999

    def lookup(file):
        return lengths[file]

    with patch("results.queries.file_num_entries", side_effect=lookup):
        jobs = list(queries.iter_windowed_files(["f1", "f2"], all_events=False))

    # f1 overlaps the window; f2 starts at/after TEST_EVENT_STOP (20000) -
    # entirely past the window, skipped.
    assert [file for _n, file, _offset, _total in jobs] == ["f1"]


def test_iter_windowed_files_numbers_and_totals_only_count_surviving_files():
    with patch("results.queries.file_num_entries", side_effect=_fake_file_num_entries):
        jobs = list(queries.iter_windowed_files(["f1", "f2", "f3"], all_events=False))

    file_numbers = [n for n, _file, _offset, _total in jobs]
    totals = [total for _n, _file, _offset, total in jobs]
    assert file_numbers == [1, 2]  # 1-based over the 2 surviving files, not their original position
    assert totals == [2, 2]


def test_read_windowed_file_applies_the_window_mask_given_its_offset():
    chunk = ak.Array({"mcEventWeight": np.arange(6000, 12000, dtype=float)})  # this file's own rows
    with patch("results.queries.uproot") as mock_uproot:
        handle = mock_uproot.open.return_value.__enter__.return_value
        handle.__getitem__.return_value.arrays.return_value = chunk
        rows = queries.read_windowed_file("f2", event_offset=6000, all_events=False)

    assert len(rows) == 2000  # event_idx 10000..11999 within this file
    assert ak.min(rows["mcEventWeight"]) == queries.TEST_EVENT_START


def test_read_windowed_file_returns_none_when_nothing_survives():
    chunk = ak.Array({"mcEventWeight": np.arange(0, 100, dtype=float)})
    with patch("results.queries.uproot") as mock_uproot:
        handle = mock_uproot.open.return_value.__enter__.return_value
        handle.__getitem__.return_value.arrays.return_value = chunk
        rows = queries.read_windowed_file("f1", event_offset=0, all_events=False)

    assert rows is None


def _fake_tree(chunks):
    """Stand in for uproot's tree: .iterate() hands back batches, .arrays()
    the lot."""
    tree = MagicMock()
    tree.iterate.side_effect = lambda **kw: iter(chunks)
    tree.arrays.side_effect = lambda: ak.concatenate(chunks)
    return tree


def _patched_uproot(chunks):
    mock = patch("results.queries.uproot").start()
    mock.open.return_value.__enter__.return_value.__getitem__.return_value = _fake_tree(chunks)
    return mock


def test_batched_read_sees_exactly_what_a_whole_file_read_would():
    chunks = [ak.Array({"mcEventWeight": np.arange(i * 1000, (i + 1) * 1000, dtype=float)})
              for i in range(12)]  # 12k events, batched 1k at a time
    try:
        _patched_uproot(chunks)
        batched = ak.concatenate(list(
            queries.iter_windowed_batches("f", 4000, all_events=False, events_per_batch=1000)))
    finally:
        patch.stopall()

    # events 4000..15999; the window keeps 10000..19999 -> 10000..15999
    assert len(batched) == 6000
    assert ak.min(batched["mcEventWeight"]) == 6000   # = event_idx 10000
    assert ak.max(batched["mcEventWeight"]) == 11999  # = event_idx 15999


def test_batches_are_bounded_by_events_per_batch():
    chunks = [ak.Array({"mcEventWeight": np.arange(i * 500, (i + 1) * 500, dtype=float)})
              for i in range(20)]
    try:
        _patched_uproot(chunks)
        sizes = [len(b) for b in
                 queries.iter_windowed_batches("f", 10_000, all_events=True, events_per_batch=500)]
    finally:
        patch.stopall()

    assert sizes and max(sizes) <= 500  # never the whole 10k file at once


def test_preselection_reads_only_missing_datasets_and_uses_event_weights(tmp_path):
    import uproot

    output = tmp_path / "weights.root"
    with uproot.recreate(output) as handle:
        tree = handle.mktree("atlas_xaod_tree", {"weight": "float64", "passed": "bool"})
        tree.extend({"weight": np.array([3., 2., -1.]), "passed": np.array([True, False, True])})
    cfg = FetchConfig(background=["user.test:known", "user.test:unknown"], results_preselection_efficiencies={"user.test:known": 0.1})
    with patch.object(queries, "deliver_all", return_value={"preselection_1": [output]}) as deliver:
        assert queries.background_preselection_efficiencies(cfg, cfg.background) == {"user.test:known": 0.1, "user.test:unknown": 0.5}
    samples, _ = deliver.call_args.args
    assert [s.Dataset.dataset for s in samples] == ["user.test:unknown"]
    selection = samples[0].Query.generate_selection_string()
    for expected in (cfg.active_trigger, cfg.containers.jets, "mcEventWeight", "tdt_jet_passed", "30.0"):
        assert expected in selection
    assert deliver.call_args.kwargs["fail_if_incomplete"]
