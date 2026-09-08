# CalRatio BDT

This repo brings together all the code used to fetch, check, and (eventually) train the CalRatio BDT. Everything currently lives in one installable package, `data_fetch`:

- `config.py` - YAML config loading, the `FetchConfig`/`DatasetInfo` dataclasses, and dataset planning
- `query.py` - builds and submits the ServiceX query (`build_query`, `build_sample`, `deliver_all`)
- `driver.py` - reads ServiceX's delivered files and drives one dataset's fetch (`iter_chunks`, `run_fetch`)
- `processing.py` - turns a raw chunk into training rows (jet/track selection, signal labeling, CalRatio cut)
- `fetch.py` - the `fetch` CLI command
- `check.py` - the `fetch-check` CLI command

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## `fetch` - pull training data from ServiceX

Reads a YAML config listing signal/background datasets, submits them to ServiceX, scores tracks with the track-pileup model, and writes one parquet (plus a `_n_events.json` metadata sidecar) per dataset.

```bash
fetch -v
```

(Uses `data_fetch/samples.yaml` by default; pass a different path as an argument to override. See `fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

## `fetch-check` - validate and inspect fetched output

Scans a directory of `fetch`'s output parquet files, summarizes each dataset (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found.

```bash
fetch-check /path/to/output_dir
```

Writes `fetch_check_report.html` in the current directory by default; use `--report` to choose a different path.

## Testing

```bash
pytest
```

Runs automatically in GitLab CI (`.gitlab-ci.yml`) on every push and merge request.