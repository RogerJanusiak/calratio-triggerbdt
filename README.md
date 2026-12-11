# CalRatio BDT

The `rjbdt` CLI fetches training data, trains the per-jet veto BDT, scores held-out events, and combines the reports.

| Analysis step | Where to read the code |
| --- | --- |
| Input containers, datasets, cuts and units | [core/config.py](core/config.py), [core/samples.yaml](core/samples.yaml) |
| Events and objects requested from ServiceX | [fetch/query.py](fetch/query.py) for training, [results/queries.py](results/queries.py) for evaluation |
| CalRatio cut, LLP matching and track features | [core/processing.py](core/processing.py) |
| Jet labels, training weights and train/validation split | [fetch/processing.py](fetch/processing.py), [train/training.py](train/training.py) |
| Current trigger and BDT decisions | [results/base_emulation.py](results/base_emulation.py), [results/veto_emulation.py](results/veto_emulation.py) |
| Event counts and JZ normalization | `_score_file` and `_combine_datasets` in [results/scan.py](results/scan.py), [core/weighting.py](core/weighting.py) |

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

`rjbdt fetch` and `rjbdt results` default to AOD and read the HLT jets, HLT tracks, and `TruthParticles`. Pass `--daod` to select the offline DAOD collections, including when the config specifies DAOD.

For AODs the query is also restricted to the `HLT_j0_L1jJ160` trigger (`trigger:` in the YAML; null disables it): only events that fired it, and only jets matching an HLT jet from it (dR < 0.01), are kept. DAODs carry no HLT navigation, so this is skipped for them. HLT jets also have no `Width` attribute, so on AOD `jet_width` is NaN.

(Uses `core/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

By default, fetch reads up to 20,000 events per dataset before the training/validation split. For AOD, this counts events after the ServiceX trigger selection. The configured files can yield fewer events. Use `--max-events N` for a smaller sample. Fetch skips existing datasets, so use a fresh `--output-dir` when rebuilding an older sample.

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

Once fetching is done, every run also writes a fetch report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `fetch_report.html` in the current directory by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a fetch report) is left alone.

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

## `rjbdt results` - score the veto BDT on held-out data

Results excludes training events by dataset DID, run number and event number. Point `--training-dir` to the fetch output used for the model (default `training_data/` or the configured `output_dir`). New fetch metadata records every reserved event. Older fetches exclude all IDs represented in the training parquet and verify its row count against the metadata. By default, results scores every eligible event in every available file. Use `--limited-events` to take up to 10,000 eligible events per dataset in sorted file order. The ROC dropdown opens on all datasets combined. Choose a signal dataset to compare it with the combined background, or a background dataset to compare it with the combined signal. Each ROC includes the corresponding current-trigger operating point.

```bash
rjbdt results
rjbdt results --limited-events
```

The default config ships with its AOD file lists. Fetch requests two files per signal dataset and 50, 24 and four files for JZ1, JZ2 and JZ3 respectively. The bounded results run multiplies these limits by three, capped at the available inputs.

The results ROC measures background acceptance among preselected events. Each JZ slice contributes in proportion to its cross section, generator filter efficiency, and generator-weighted results preselection efficiency. The report also gives the current trigger acceptance including preselection for the scored background datasets.

With a trigger enabled on AOD, the scoring files contain only selected events. Results reuses the existing scoring queries and raw checkpoints and requests a separate, cacheable background transform with just the event weight and a pass flag. To reuse a known efficiency, set `results_preselection_efficiencies` in the YAML config to a mapping from the exact dataset DID to its measured fraction. Use the sum of generator weights passing the configured trigger with a matched jet of at least 30 GeV divided by the sum before those cuts, on representative input from the same production. Update these values when changing the selection. With DAOD or a disabled trigger, the results query retains every event and no normalization transform is needed.

Work is split one **file** per worker process, so a single large dataset uses the whole pool rather than one core, and only one file's events are ever in memory at a time. `--workers` defaults to the CPU quota this process is actually allowed (a cgroup quota on a cluster pod, not the node's core count), since oversubscribing makes every worker slower and multiplies memory.

Each file's contribution is written to `--checkpoint-dir` (default `results_checkpoints_all_by_id/` for all events and `results_checkpoints_by_id/` for limited runs) as soon as it is scored, recording which dataset and file it came from. A rerun skips any file already recorded there and restores its saved contribution instead, so an interrupted scan resumes rather than starting over - a full `--all-events` scan is hours long, and analysis-facility pods get recycled mid-run. Resuming reproduces the uninterrupted totals exactly: restored files are folded in before any normalization, because a dataset's weight scaling depends on the sum of weights over all of its files.

Pass `--no-resume` to rescore everything (still writing checkpoints), or delete the directory. Changing the score cuts or the veto model makes existing checkpoints meaningless, so a manifest of those inputs is verified on resume and a mismatch is refused rather than silently mixed.

The results command prints how many files were restored or need scoring, then reports each completed dataset.

## `rjbdt pages` - combine the reports into one file

Combines whichever of the three reports above exist (`fetch_report.html`, `train_report.html`, `results_report.html`) into a single self-contained HTML file: one shared header, then each report stacked as its own section with a short "what this page shows" description prepended. Missing reports are skipped, not an error.

```bash
rjbdt pages
```

Writes `public/index.html` by default - matching [GitLab Pages](https://docs.gitlab.com/ee/user/project/pages/)' convention, so `git add public/index.html && git commit` is all it takes to publish it: the repo's `pages` CI job (`.gitlab-ci.yml`) just hands whatever's committed there to GitLab Pages, it doesn't regenerate anything itself (the real reports need ServiceX/training data this repo's CI doesn't have). Pass `--fetch-report`/`--train-report`/`--results-report` to point at reports somewhere other than the current directory, or `--output`/`-o` for a different file location.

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