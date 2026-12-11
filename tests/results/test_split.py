import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import uproot

from results.split import heldout_files, selected_batches, training_ids


def test_split_excludes_reserved_ids_independently_of_order(tmp_path):
    (tmp_path / "test_n_events.json").write_text(json.dumps({
        "dataset": "test", "n_events": 2, "reserved_events": [[1, 1], [1, 2]],
    }))
    # Event 2 was reserved by fetch but its sub-threshold jet never entered results.
    paths = []
    for name, runs, events in [("b", [1, 1], [4, 1]), ("a", [2, 1], [1, 3])]:
        path = tmp_path / f"{name}.root"
        with uproot.recreate(path) as handle:
            tree = handle.mktree("atlas_xaod_tree", {"runNumber": "uint32", "eventNumber": "uint64"})
            tree.extend({"runNumber": np.array(runs), "eventNumber": np.array(events)})
        paths.append(path)
    for inputs in [paths, reversed(paths)]:
        batches = [b for f, selection in heldout_files(inputs, tmp_path, "test", False)
                   for b in selected_batches(f, selection)]
        kept = [(int(r), int(e)) for b in batches for r, e in zip(b.runNumber, b.eventNumber)]
        assert kept == [(2, 1), (1, 3), (1, 4)]


def test_legacy_training_requires_all_jet_rows(tmp_path):
    meta = {"dataset": "test", "n_jets": 3}
    (tmp_path / "test_n_events.json").write_text(json.dumps(meta))
    table = pa.table({"runNumber": [1, 1, 1], "eventNumber": [5, 5, 9]})
    pq.write_table(table, tmp_path / "test_000.parquet")
    assert training_ids(tmp_path, "test") == {(1, 5), (1, 9)}
    (tmp_path / "test_000.parquet").unlink()
    with pytest.raises(ValueError, match="Incomplete training parquet"):
        training_ids(tmp_path, "test")


@pytest.mark.parametrize("all_events, expected", [(False, 10_000), (True, 13_501)])
def test_bounded_and_uncapped_reads_span_batches(tmp_path, all_events, expected):
    (tmp_path / "ds_n_events.json").write_text(json.dumps({
        "dataset": "ds", "n_events": 1, "reserved_events": [[1, 5000]]
    }))
    files = []
    for start, stop in [(0, 5001), (5001, 13502)]:
        path = tmp_path / f"f{start}.root"
        with uproot.recreate(path) as handle:
            tree = handle.mktree("atlas_xaod_tree", {"runNumber": "uint32", "eventNumber": "uint64"})
            tree.extend({"runNumber": np.ones(stop - start), "eventNumber": np.arange(start, stop)})
        files.append(path)
    batches = [b for f, indices in heldout_files(files, tmp_path, "ds", all_events)
               for b in selected_batches(f, indices)]
    events = np.concatenate([b.eventNumber.to_numpy() for b in batches])
    assert events.size == expected
    assert 5000 not in events
    assert events[-1] == expected
    assert max(map(len, batches)) <= 5000
