# CalRatio BDT

This repo brings together all the code used to fetch, check, and train the CalRatio BDT, in one installable package spanning two sub-packages, `fetch` and `train`:

- `config.py` - YAML config loading, the `FetchConfig`/`DatasetInfo` dataclasses, and dataset planning
- `query.py` - builds and submits the ServiceX query (`build_query`, `build_sample`, `deliver_all`)
- `driver.py` - reads ServiceX's delivered files and drives one dataset's fetch (`iter_chunks`, `run_fetch`)
- `processing.py` - turns a raw chunk into training rows (jet/track selection, signal labeling, CalRatio cut)
- `fetch.py` - the `rjbdt fetch` CLI command
- `check.py` - the `rjbdt fetch check` CLI command
- `train/train.py` - the `rjbdt train` CLI command
- `train/training.py` - trains the jet-level veto BDT on `rjbdt fetch`'s output (see [train/README.md](train/README.md))

All three are subcommands of one unified `rjbdt` entry point (see `rjbdt.py`), installed by `pip install -e`.

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## `rjbdt fetch` - pull training data from ServiceX

Reads a YAML config listing signal/background datasets, submits them to ServiceX, scores tracks with the track-pileup model, and writes one parquet (plus a `_n_events.json` metadata sidecar) per dataset.

```bash
rjbdt fetch -v
```

(Uses `fetch/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

## `rjbdt fetch check` - validate and inspect fetched output

Scans a directory of `rjbdt fetch`'s output parquet files, summarizes each dataset (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found.

```bash
rjbdt fetch check
```

Defaults to the fetch default output directory; pass a path to target a different one. Writes `fetch_check_report.html` in the current directory by default; use `--report` to choose a different path.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a check report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [train/README.md](train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train /path/to/output_dir -o veto_bdt_xgb.json
```

## Testing

```bash
pytest
```

Runs automatically in GitLab CI (`.gitlab-ci.yml`) on every push and merge request.