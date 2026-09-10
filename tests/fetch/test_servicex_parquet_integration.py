"""
Integration test: run a live ServiceX query for one small dataset, then check
that `rjbdt fetch`'s own production pipeline (driver.run_fetch) writes a
parquet whose jet-level distributions match the raw ServiceX output.

Uses a background (JZ) dataset deliberately: processing.compute_signal_label
returns all-False for `is_signal=False`, so `transform_to_training`'s
`mask = ~is_llp` keeps every jet - a background dataset gets no jet-level
selection at all. That means the raw ServiceX output and the fetch's parquet
output should carry the exact same jets, in the exact same order, so this
test can compare them directly instead of re-implementing the selection
logic (which is already covered by tests/fetch/test_processing.py).

Needs live ServiceX credentials (a `.servicex`/`servicex.yaml` found by
walking up from cwd - see servicex.Configuration.read()). Skipped
automatically when none are found. In CI, `.gitlab-ci.yml`'s before_script
writes one from the SERVICEX_TOKEN/SERVICEX_ENDPOINT CI/CD variables - see
the README's Testing section.
"""

from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot
from scipy.stats import ks_2samp
from servicex.configuration import Configuration

from fetch.check import build_histogram_figure
from fetch.config import FetchConfig, parse_dataset
from fetch.driver import run_fetch
from fetch.query import build_sample, deliver_all, load_track_model

pytestmark = pytest.mark.servicex

# 1 file, ~130 events (see fetch/samples.yaml) - small and fast, and since
# it's background, unfiltered end to end (see module docstring).
BACKGROUND_DATASET = (
    "mc23_13p6TeV:mc23_13p6TeV.801165.Py8EG_A14NNPDF23LO_jj_JZ0.deriv.DAOD_LLP1"
    ".e8514_s4159_r15224_p7077"
)

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"

# Fields written straight from the raw jet branches with no math applied
# (see processing.build_jets) - the ones a background dataset can compare
# directly against the raw ServiceX output.
COMPARE_FIELDS = ["jet_pt", "jet_eta", "jet_phi", "jet_timing", "jet_width", "jet_emf"]

# Fixed (non-tmp_path) location so `.gitlab-ci.yml` can publish it as a CI
# artifact - see the "test-output/" entry in .gitignore.
PLOT_DIR = Path(__file__).resolve().parents[2] / "test-output" / "servicex_vs_parquet"

KS_P_VALUE_MIN = 0.99  # background is unfiltered, so distributions should be all but identical


def _servicex_credentials_available() -> bool:
    try:
        config = Configuration.read()
    except NameError:
        return False
    return any(endpoint.token for endpoint in config.api_endpoints)


@pytest.mark.skipif(
    not _servicex_credentials_available(),
    reason="No ServiceX credentials found (.servicex/servicex.yaml) - see README's Testing section",
)
def test_fetch_parquet_matches_raw_servicex_output_for_background_dataset(tmp_path):
    config = FetchConfig(num_files=1, max_events=None, track_model=TINY_TRACK_MODEL_PATH)
    sample = build_sample("0001_JZ0", BACKGROUND_DATASET, is_signal=False, config=config)

    results = deliver_all([sample], config)
    files = results["0001_JZ0"]
    assert files, "ServiceX returned no files for the JZ0 integration-test dataset"

    # --- raw side: flatten the jet branches straight out of the delivered files
    raw_chunks = [uproot.open(f)["atlas_xaod_tree"].arrays() for f in files]  # type: ignore
    raw = ak.concatenate(raw_chunks, axis=0) if len(raw_chunks) > 1 else raw_chunks[0]
    assert len(raw) > 0, "no events survived ServiceX's own preselection"

    raw_arrays = {field: ak.to_numpy(ak.flatten(raw[field], axis=1)) for field in COMPARE_FIELDS}

    # --- parquet side: run the exact same production pipeline over the same files
    model = load_track_model(TINY_TRACK_MODEL_PATH)
    info = parse_dataset(BACKGROUND_DATASET, is_signal=False)
    output = str(tmp_path / "jz0.parquet")

    n_jets = run_fetch(BACKGROUND_DATASET, files, info, config, output, model=model)

    n_jets_raw = len(raw_arrays["jet_pt"])
    assert n_jets == n_jets_raw, (
        "background datasets get no jet-level selection (see "
        "processing.compute_signal_label), so the parquet should carry "
        "exactly as many jets as the raw ServiceX output"
    )

    chunk_files = sorted(tmp_path.glob("jz0_*.parquet"))
    written = ak.concatenate([ak.from_parquet(p) for p in chunk_files])
    parquet_arrays = {field: ak.to_numpy(written[field]) for field in COMPARE_FIELDS}

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    failures = []
    for field in COMPARE_FIELDS:
        raw_vals = raw_arrays[field]
        parquet_vals = parquet_arrays[field]

        raw_finite = raw_vals[np.isfinite(raw_vals)]
        parquet_finite = parquet_vals[np.isfinite(parquet_vals)]

        fig = build_histogram_figure(
            field,
            [
                ("raw ServiceX", raw_finite, np.ones_like(raw_finite), "#4C72B0"),
                ("fetch parquet", parquet_finite, np.ones_like(parquet_finite), "#DD8452"),
            ],
        )
        fig.savefig(PLOT_DIR / f"{field}.png", dpi=100)
        plt.close(fig)

        # Primary check: background jets aren't reordered or filtered, so
        # the two sides should be the very same values in the very same order.
        if not np.allclose(parquet_vals, raw_vals, rtol=1e-6, atol=1e-9, equal_nan=True):
            failures.append(f"{field}: values differ element-by-element")
            continue

        # The comparison the plot is actually showing: the two distributions
        # must be statistically indistinguishable, not just paired-equal -
        # this is what would catch a real divergence if the element-order
        # assumption above ever stops holding (e.g. a future multi-file run).
        _, p_value = ks_2samp(raw_finite, parquet_finite)
        if p_value <= KS_P_VALUE_MIN:
            failures.append(f"{field}: KS test p={p_value:.4g}, distributions diverge")

    assert not failures, "\n".join(failures)
