# CalRatio BDT

The `rjbdt` CLI fetches training data, trains the per-jet veto BDT, scores held-out events, and combines the reports.

| Analysis step | Where to read the code |
| --- | --- |
| Input containers, datasets, cuts and units | [calratiotriggerbdt/core/config.py](calratiotriggerbdt/core/config.py), [calratiotriggerbdt/core/samples.yaml](calratiotriggerbdt/core/samples.yaml) |
| Events and objects requested from ServiceX | [calratiotriggerbdt/fetch/query.py](calratiotriggerbdt/fetch/query.py) for training, [calratiotriggerbdt/test/queries.py](calratiotriggerbdt/test/queries.py) for evaluation |
| CalRatio cut, LLP matching and track features | [calratiotriggerbdt/core/processing.py](calratiotriggerbdt/core/processing.py) |
| Jet labels, training weights and train/validation split | [calratiotriggerbdt/fetch/processing.py](calratiotriggerbdt/fetch/processing.py), [calratiotriggerbdt/train/training.py](calratiotriggerbdt/train/training.py) |
| Current trigger and BDT decisions | [calratiotriggerbdt/test/base_emulation.py](calratiotriggerbdt/test/base_emulation.py), [calratiotriggerbdt/test/veto_emulation.py](calratiotriggerbdt/test/veto_emulation.py) |
| Event counts and JZ normalization | `_score_file` and `_combine_datasets` in [calratiotriggerbdt/test/scan.py](calratiotriggerbdt/test/scan.py), [calratiotriggerbdt/core/weighting.py](calratiotriggerbdt/core/weighting.py) |

The Python package lives in `calratiotriggerbdt/`. The [jet veto model](models/veto_bdt_xgb.json) is the default training output and scoring input. For track scores, the editable checkout reads `../calratio-trackbdt/models/track_pileup_xgb.json` from the sibling repository.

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

`rjbdt fetch` and `rjbdt test` default to AOD and read the HLT jets, HLT tracks, and `TruthParticles`. Pass `--daod` to select the offline DAOD collections, including when the config specifies DAOD.

For AODs the query is also restricted to the `HLT_j0_L1jJ160` trigger (`trigger:` in the YAML; null disables it): only events that fired it, and only jets matching an HLT jet from it (dR < 0.01), are kept. DAODs carry no HLT navigation, so this is skipped for them. HLT jets also have no `Width` attribute, so on AOD `jet_width` is NaN.

(Uses `calratiotriggerbdt/core/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

By default, fetch reads up to 20,000 events per dataset before the training/validation split. For AOD, this counts events after the ServiceX trigger selection. The configured files can yield fewer events. Use `--max-events N` for a smaller sample. Fetch skips existing datasets, so use a fresh `--output-dir` when rebuilding an older sample.

Every jet is written regardless of whether it would pass the trigger's GEV/CalRatio cuts - `passes_gev`/`passes_calratio` are kept as columns so those cuts can be applied (or changed) downstream without re-fetching.

Once fetching is done, every run also writes a fetch report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `pages/fetch_report.html` by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a fetch report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [calratiotriggerbdt/train/README.md](calratiotriggerbdt/train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train -o models/veto_bdt_xgb.json
```

Defaults to the fetch default output directory; pass a path to target a different one. Every run also writes `pages/train_report.html` by default - a self-contained report with the training log and the standard diagnostic plots (eval-metric curve, overtraining check, ROC, feature importance); pass `--no-report` to skip it, or `--report-path` for a different location.

## `rjbdt test` - score the veto BDT on held-out data

Results excludes training events by dataset DID, run number and event number. Point `--training-dir` to the fetch output used for the model (default `training_data/` or the configured `output_dir`). New fetch metadata records every reserved event. Older fetches exclude all IDs represented in the training parquet and verify its row count against the metadata. By default, results scores every eligible event in every available file. Use `--limited-events` to take up to 10,000 eligible events per dataset in sorted file order. The ROC dropdown opens on all datasets combined. Choose a signal dataset to compare it with the combined background, or a background dataset to compare it with the combined signal. Each ROC includes the corresponding current-trigger operating point.

```bash
rjbdt test
rjbdt test --limited-events
```

The default config ships with its AOD file lists. Fetch requests two files per signal dataset and 50, 24 and four files for JZ1, JZ2 and JZ3 respectively. The bounded results run multiplies these limits by three, capped at the available inputs.

Running `rjbdt test` uses all held-out events by default. Each dataset selection shows a full-trigger ROC (all held-out events in the denominator) and an after-preselection ROC (events passing the seed, with a fiducial LLP required for signal). Both use the same passing events and show the current trigger. The “All datasets except JZ1” option shows both ROCs with all contributing signal datasets.

The scoring query retains generator weights, event IDs and the preselection decision for both classes, including LLP truth for signal failing the seed. Training IDs are excluded before counting either denominator. Each JZ slice is normalized using its inclusive held-out generator weight and expected yield. Its selected yield therefore includes the preselection fraction once. Signal datasets contribute equally in each view. Selected-only checkpoints lack the inclusive signal denominator. Dual-ROC runs use a separate checkpoint directory.

Work is split one **file** per worker process, so a single large dataset uses the whole pool rather than one core, and only one file's events are ever in memory at a time. `--workers` defaults to the CPU quota this process is actually allowed (a cgroup quota on a cluster pod, not the node's core count), since oversubscribing makes every worker slower and multiplies memory.

Each file's contribution is written to `--checkpoint-dir` (default `test_checkpoints_inclusive_all/` for all events and `test_checkpoints_inclusive_limited/` for limited runs) as soon as it is scored, recording which dataset and file it came from. A rerun skips any file already recorded there and restores its saved contribution instead, so an interrupted scan resumes rather than starting over - a full `--all-events` scan is hours long, and analysis-facility pods get recycled mid-run. Resuming reproduces the uninterrupted totals exactly: restored files are folded in before any normalization, because a dataset's weight scaling depends on the sum of weights over all of its files.

If the corresponding default test checkpoint directory is absent, the command reuses the existing `results_checkpoints_inclusive_*` directory. Pass `--no-resume` to rescore everything (still writing checkpoints), or delete the directory. Changing the score cuts or the veto model makes existing checkpoints meaningless, so a manifest of those inputs is verified on resume and a mismatch is refused rather than silently mixed.

The test command shows progress while checking checkpoints and scoring files. Restored files count toward the total. Interactive runs show active datasets and worker counts, and redirected logs record each completed dataset.

## `rjbdt pages` - combine the reports into one file

Combines whichever of the three reports above exist (`pages/fetch_report.html`, `pages/train_report.html`, `pages/test_report.html`) into a single self-contained HTML file: one shared header, then each report stacked as its own section with a short "what this page shows" description prepended. Missing reports are skipped. When the default test report is absent, `rjbdt pages` also looks for the legacy `pages/results_report.html`.

```bash
rjbdt pages
```

The individual reports in `pages/` are gitignored. To publish a snapshot, run `rjbdt pages` and commit `pages/site/index.html`. GitHub Actions runs the offline tests on pull requests and pushes to `main`. After the tests pass on `main`, it deploys `pages/site/` to GitHub Pages. Set the publishing source to **GitHub Actions** under **Settings → Pages**. Use `--fetch-report`, `--train-report`, and `--test-report` for custom input paths or `--output` for a different combined file.

## Testing

```bash
pytest
```

Merge requests and the default branch run the offline suite with `pytest -m "not servicex"`.

To run the live ServiceX integration test locally, use `pytest -m servicex` with your
usual ServiceX credentials. The test queries one JZ0 file, compares the fetched parquet
with the ServiceX output, and writes plots to `test-output/servicex_vs_parquet/`.
