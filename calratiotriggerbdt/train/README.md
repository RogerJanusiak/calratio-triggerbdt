# train

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from the `.parquet` output of the [`fetch`](../fetch) `rjbdt fetch` command.

Instead of a hard "is there any non-pileup track within dR" cut, this BDT takes a fixed-length summary of the track-pileup-BDT scores of every track within `track_jet_delta_r` of a jet as features, and learns the keep/reject decision directly against the `signal` (truth LLP match) label - which should also help reject QCD that a hard dR cut alone lets through.

## Modules

- `train.py` - the `rjbdt train` CLI command. Takes the input directory and output paths and hands off to `training.py`.
- `training.py` - the actual work:
  - Training hyperparameters (features, label, sample size, train/val split, XGBoost params, eval metric, boosting rounds, early stopping) are fixed as module-level constants.
  - `load_data` - reads every `*.parquet` file in the input directory, optionally applies the `passes_gev`/`passes_calratio` cuts written by `fetch` (kept as columns rather than pre-applied, so they can be turned on/off without re-fetching - both default to off, so training sees every jet unless asked otherwise), builds the fixed-length per-jet features from the jagged `track_pileup_score`/`track_dr` columns, and subsamples.
  - `train` - randomly splits rows into train/validation (`VAL_FRAC=0.2`), trains an XGBoost booster with early stopping, saves the model, and (by default) writes the training report - see below.
- `report.py` - the training report:
  - Four diagnostic figures: the eval-metric curve (train vs val per boosting round), the model-score distribution split by signal/background and train/val (the overtraining check - a class's train and val histograms visibly diverging means the model memorized training rows), a weighted ROC-style curve (signal efficiency vs background acceptance on the held-out val split, computed by `weighted_roc_curve`), and XGBoost's feature importance.
  - `render_training_report` - writes a single self-contained HTML file (plots inlined as base64 PNGs, same approach as [`rjbdt fetch`'s fetch report](../../README.md#rjbdt-fetch---pull-training-data-from-servicex)) with a run summary table, the plots, and the full training log.

See the repo-level [README](../../README.md) for install instructions.

## Usage

```bash
rjbdt train <INPUT_DIR> [OPTIONS]
```

Example:

```bash
rjbdt train -o models/veto_bdt_xgb.json
```

Every run writes `pages/train_report.html` (self-contained: run summary, the four diagnostic plots, and the full training log - including XGBoost's `verbose_eval` progress table, which normally only prints to stdout) by default. Pass `--report-path` for a different location, or `--no-report` to skip it entirely:

```bash
rjbdt train /path/to/fetch/output -o models/veto_bdt_xgb.json --report-path reports/run1.html
rjbdt train /path/to/fetch/output -o models/veto_bdt_xgb.json --no-report
```

The same four plots can also be saved as standalone PNGs (independent of the report) via `--plot-dir`:

```bash
rjbdt train /path/to/fetch/output -o models/veto_bdt_xgb.json --plot-dir plots/
```

### Arguments and Options

| Option | Short | Default | Description |
|---|---|---|---|
| `INPUT_DIR` (argument) | | fetch default output dir | Directory of `fetch`'s `rjbdt fetch` output - every `*.parquet` file in it is used. |
| `--output` | `-o` | `models/veto_bdt_xgb.json` | Path to save the trained model (XGBoost JSON format). |
| `--report-path` | `-r` | `pages/train_report.html` | Where to write the training report. |
| `--report`/`--no-report` | | `--report` (on) | Write the training report. On by default; pass `--no-report` to skip it. |
| `--plot-dir` | | none | If set, also save the four diagnostic plots here as standalone PNGs. |
| `--gev-cut` | | off | Restrict training to jets passing the trigger's GEV cut (`passes_gev`). |
| `--calratio-cut` | | off | Restrict training to jets passing the trigger's CalRatio cut (`passes_calratio`). |
| `--verbose` | `-v` | warnings only | Increase logging: `-v` for INFO, `-vv` for DEBUG (independent of what the report captures - the report always gets the full INFO-level log regardless of this flag). |

### Training Parameters

Features - `jet_pt`, `jet_eta`, `jet_timing`, `jet_width`, `jet_emf` (jet kinematics + calorimeter shower-shape moments) plus `n_tracks`, `min_track_score`, `max_track_score`, `mean_track_score`, `min_track_dr` (derived from the jagged `track_pileup_score`/`track_dr` columns per jet; a jet with no nearby tracks gets `NaN` for the four score/dr features, which XGBoost handles natively as a missing value rather than a fabricated finite number) - label (`signal`), the random train/val split (`VAL_FRAC=0.2`), sample size (2,000,000, applied to the train split only - see "Train/val split" below), eval metric (`auc`), boosting rounds (500), early stopping (20 rounds), and XGBoost hyperparameters (`learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`) are fixed as module-level constants at the top of `training.py`. Edit those constants directly to change how training runs.

`fetch` writes every jet regardless of the trigger's GEV/CalRatio cuts, keeping `passes_gev`/`passes_calratio` as columns rather than dropping jets (see `fetch/processing.py`). `load_data` leaves both cuts off by default, so training sees every jet in the parquet; pass `apply_gev_cut`/`apply_calratio_cut` (or the CLI's `--gev-cut`/`--calratio-cut`) to restrict to jets the trigger would actually keep. `jet_emf` as a feature captures residual information (how deep into the passing region a jet sits, or how far outside it), not the pass/fail decision itself - it stays a useful feature either way the cuts are set.

### Weighting

Each row's XGBoost sample weight (`load_data`'s `weight` column) is `mcEventWeight` for background rows, and a flat `1.0` for every signal row. Background needs the raw weight because it already carries the correct relative cross-section normalization between the pooled JZ slices; signal gets a flat weight instead because the signal DIDs are independent `mH`/`mS`/`ct` benchmark points whose absolute `mcEventWeight` scales differ from each other by orders of magnitude and aren't comparable across points - a physically meaningful weight only exists *within* one benchmark point, not across them, so every signal jet counts equally rather than trying to compare those scales. `scale_pos_weight` (computed from summed weight per class, not raw row counts) then balances this flat-weighted signal total against background's real physics-weighted total, so the BDT sees comparable total weight from both classes rather than being dominated by whichever has more raw rows. Rows with non-positive weight are dropped before training, since XGBoost's `DMatrix` requires strictly positive weights and errors out otherwise - signal rows are always `1.0` so this only ever drops background rows with a real negative-weight fraction; `train()` logs how many rows this drops.

**`min_child_weight` is set to 0** (XGBoost's default is 1). Background's raw `mcEventWeight` can sit many orders of magnitude below 1 for the higher-pT-hat JZ slices, so a leaf built mostly from those rows can have its summed hessian mass silently fall under XGBoost's default 1.0 floor, rejecting every split there: the "trained" model comes out as 0 trees, a constant prediction, AUC exactly 0.5. `min_child_weight=0` removes that floor - correct here since background's small-scale weights are real physics quantities, not a stand-in for how much data supports a split.

### Train/val split

`train` splits by event, not by jet row: `VAL_FRAC` (0.2) of *events* go to validation, the rest to train, and every jet belonging to one event stays on that event's side of the split. The per-event key is `(dsid, runNumber, eventNumber)` - the real ATLAS event identifier, not `event_idx` (which is only a per-fetch-run counter that resets to 0 for each of a signal point's separate reconstruction campaigns, so it can't disambiguate events across campaigns sharing the same `dsid`). Splitting whole events avoids leakage from event-level conditions (e.g. pileup) that sibling jets in the same event would otherwise share across train and val. This replaced an earlier ordered split on `event_idx` itself, which relied on each dataset having far more events than the train cutoff; now that `fetch` caps every dataset at a fixed `max_events` (see `core/config.py`), an ordered cutoff at that same scale would leave validation empty. `SAMPLE_SIZE` (2,000,000) is applied to the train split only, after splitting, at the row level - not to the combined pool beforehand, which would let the much bigger validation pool crowd out training rows. `load_data`/`train` log the row counts so all of this is visible.
