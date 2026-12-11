# fetch

Fetches signal/background datasets from ServiceX, scores tracks with the track-pileup model, applies jet/track selection, labels signal jets, and writes one parquet (plus a metadata sidecar) per dataset - driven by a YAML config listing the samples to fetch.

## Modules

- `query.py` - builds the ServiceX query and submits it (`build_query`, `build_sample`, `deliver_all`)
- `driver.py` - reads ServiceX's delivered files and drives one dataset's fetch end to end (`run_fetch`, using `core/processing.py`'s `iter_chunks`), writing chunked parquet + the `_n_events.json` sidecar
- `processing.py` - turns one raw chunk into training rows: signal labeling, the GEV/CalRatio cuts (kept as `passes_gev`/`passes_calratio` columns rather than dropping jets), and `transform_to_training` itself - built on `core/processing.py`'s jet/track kinematics and nearby-track matching, which are shared with `results/`
- `fetch.py` - the `rjbdt fetch` CLI command, tying the above together, then writing the fetch report (below) by default once fetching is done
- `check.py` - `write_check_report`, which validates and summarizes `rjbdt fetch`'s output into an HTML report - called automatically by `fetch.py`, not its own CLI command
- `clear.py` - the `rjbdt fetch clear` CLI command, which deletes `rjbdt fetch`'s output (chunked parquet + `_n_events.json` sidecars, matching `check.py`'s own chunk-filename pattern) from a directory

`FetchConfig`/`DatasetInfo`, YAML config loading, dataset planning, and `samples.yaml` itself now live in [`core`](../core/README.md), since `train` and `results` need them too.

See the repo-level [README](../../README.md) for install/usage instructions.