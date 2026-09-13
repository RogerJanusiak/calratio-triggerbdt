# core

Code and configuration shared by `fetch`, `train`, and `results` - moved here once it was needed in more than one of them, so there's a single place to change it rather than three copies drifting apart.

## Modules

- `config.py` - `FetchConfig`/`DatasetInfo` dataclasses, YAML config loading (`load_config`), dataset provenance parsing (`parse_dataset`, `jz_index`), and fetch planning (`build_fetch_plan`)
- `samples.yaml` - the signal/background dataset list and background cross-section table every entry point (`rjbdt fetch`, `rjbdt train`, `results`) reads via `config.py`'s `DEFAULT_CONFIG_FILE`
- `features.py` - `FEATURES`/`LABEL`: the veto BDT's column schema, so `train` (which trains against it) and `results` (which scores the resulting model) can't drift apart
- `processing.py` - the jet/track feature-building blocks: `iter_chunks` (streams raw event chunks file-by-file from ServiceX's delivered files), `score_tracks` (runs the track-pileup model), `build_jets`/`build_tracks`, `match_tracks_to_jets`, `summarize_nearby_tracks`
- `weighting.py` - per-event weight formulas: `cross_section_weight` (cross-section-normalizes background across JZ slices) and `per_dsid_normalized_weight` (normalizes each signal benchmark point to sum to 1, so wildly different absolute weight scales don't dominate when pooled)
- `report.py` - self-contained-HTML-report building blocks (`HTML_STYLE`, `figure_to_data_uri`) shared by `fetch/check.py`'s fetch-check report and `train/report.py`'s training report

`fetch/processing.py` builds on top of `core/processing.py`'s generic pieces with the fetch-specific orchestration (`transform_to_training`, `compute_signal_label`, `compute_calratio_mask`) that turns them into training rows - that part stays in `fetch` since only `fetch` writes training parquet.

See the repo-level [README](../README.md) for install/usage instructions.
