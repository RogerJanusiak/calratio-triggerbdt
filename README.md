# CalRatio BDT

This repo brings together all the code used to fetch, check, and train the CalRatio BDT, in one installable package spanning two sub-packages, `fetch` and `train`:

- `config.py` - YAML config loading, the `FetchConfig`/`DatasetInfo` dataclasses, and dataset planning
- `query.py` - builds and submits the ServiceX query (`build_query`, `build_sample`, `deliver_all`)
- `driver.py` - reads ServiceX's delivered files and drives one dataset's fetch (`iter_chunks`, `run_fetch`)
- `processing.py` - turns a raw chunk into training rows (jet/track selection, signal labeling, CalRatio cut)
- `weighting.py` - `cross_section_weight`, the background JZ-slice normalization formula shared by `check.py`'s report plots and `train/training.py`'s BDT weighting
- `fetch.py` - the `rjbdt fetch` CLI command
- `check.py` - `write_check_report`, called automatically by `rjbdt fetch` once it's done fetching (not its own CLI command)
- `train/train.py` - the `rjbdt train` CLI command
- `train/training.py` - trains the jet-level veto BDT on `rjbdt fetch`'s output (see [train/README.md](train/README.md))

Both are subcommands of one unified `rjbdt` entry point (see `rjbdt.py`), installed by `pip install -e`.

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

(Uses `fetch/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`. Background JZ0-JZ2 are skipped by default - pass `--all-jz` to include them too.)

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

Once fetching is done, every run also writes a check report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `fetch_check_report.html` in the current directory by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a check report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [train/README.md](train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train -o veto_bdt_xgb.json
```

Defaults to the fetch default output directory; pass a path to target a different one. Every run also writes `train_report.html` by default - a self-contained report with the training log and the standard diagnostic plots (eval-metric curve, overtraining check, ROC, feature importance); pass `--no-report` to skip it, or `--report-path` for a different location.

## Testing

```bash
pytest
```

Runs automatically in GitLab CI (`.gitlab-ci.yml`) on every push and merge request.

Most tests are self-contained (mocked ServiceX, synthetic awkward arrays).
One test, `tests/fetch/test_servicex_parquet_integration.py`, is a real
integration test: it submits a live ServiceX query for one small background
dataset (JZ0, 1 file), then checks that `rjbdt fetch`'s own pipeline writes a
parquet whose jet-level distributions match the raw ServiceX output -
comparing both element-by-element and via a histogram/KS-test comparison
(plots written to `test-output/servicex_vs_parquet/`, published as a CI
artifact). It needs ServiceX credentials to run:

- **Locally**: picks up whatever `.servicex`/`servicex.yaml` `rjbdt fetch`
  already uses (found by walking up from the current directory).
- **In CI**: set a `SERVICEX_TOKEN` CI/CD variable (masked) in the GitLab
  project's settings; `SERVICEX_ENDPOINT` optionally overrides the default
  (`https://servicex.af.uchicago.edu`). `.gitlab-ci.yml`'s `before_script`
  writes these into a `servicex.yaml` for the job.

If no credentials are found (either locally or in CI), the test skips itself
rather than failing.