"""YAML configuration for the trackless-QCD veto BDT training fetch."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "calratioemulation/training/current_models/track_pileup_xgb.json"
)
DEFAULT_OUTPUT_DIR = Path("/Users/rogerjanusiak/Documents/Physics/Data/QCDTraining")
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "samples.yaml"
DEFAULT_VETO_MODEL_PATH = Path("veto_bdt_xgb.json")  # rjbdt train's own default --output

TRUTH_JET_CONTAINER = "AntiKt4TruthJets"

# Top-level keys load_config handles specially, not plain FetchConfig fields.
_SPECIAL_KEYS = {"samples", "num_files_overrides", "signal", "background"}


@dataclass
class FetchConfig:
    """Everything needed to fetch veto-BDT training data for one run."""

    output_dir: Path = DEFAULT_OUTPUT_DIR
    signal: list[str] = field(default_factory=list)
    background: list[str] = field(default_factory=list)

    # --- selection: which events and objects are kept for training ---
    jet_container: str = "AntiKt4EMTopoJets"
    jet_pt_min: float = 30.0
    calratio_log_ratio_cut: float = 1.2  # min log10(1/EMFrac - 1)
    track_jet_delta_r: float = 0.4  # tracks within this dR of a jet
    llp_jet_delta_r: float = 0.4  # jet within this dR of an LLP -> signal

    llp_lxy_min: float = 2000.0  # mm
    llp_lxy_max: float = 3800.0  # mm
    llp_pt_min: float = 30.0  # GeV
    llp_abs_eta_max: float = 1.4

    # --- limits: per-dataset volume limits, for quick test runs ---
    num_files: Optional[int] = 1
    max_events: Optional[int] = 10000
    num_files_overrides: dict[str, int] = field(default_factory=dict)

    # --- background cross-section normalization (see samples.yaml) ---
    luminosity_fb: float = 1.0
    background_xsec: dict[int, dict] = field(default_factory=dict)

    track_model: Path = DEFAULT_MODEL_PATH
    ignore_cache: bool = False
    skip_existing: bool = True

    def datasets(self) -> list[tuple[str, bool]]:
        """Returns ordered datasets for fetching: signal first, then background. True/False indicates signal/background."""
        return [(d, True) for d in self.signal] + [(d, False) for d in self.background]

    def num_files_for(self, dataset: str) -> Optional[int]:
        """Returns number of files to fetch for dataset, if override present, that, else default."""
        return self.num_files_overrides.get(dataset, self.num_files)


def validate_output_dir(output_dir: Path) -> None:
    """Raise if output_dir doesn't exist, or exists but isn't a directory."""
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")
    if not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")


def load_config(path: Path) -> FetchConfig:
    raw = yaml.safe_load(path.read_text())
    if not raw:
        raise ValueError(f"Config file is empty: {path}")

    samples = raw.get("samples", {}) or {}
    signal: list[str] = [str(dataset) for dataset in samples.get("signal", []) or []]
    background: list[str] = [
        str(dataset) for dataset in samples.get("background", []) or []
    ]

    overrides = {k: v for k, v in raw.items() if k not in _SPECIAL_KEYS}

    return FetchConfig(
        signal=signal,
        background=background,
        num_files_overrides=raw.get("num_files_overrides", {}) or {},
        **overrides,
    )


# ------------------------------------------------------------------ provenance


@dataclass
class DatasetInfo:
    """Provenance parsed out of a Rucio DID, written into every output row."""

    dsid: int
    is_signal: bool
    tag: str  # "mH125_mS55_ct5320" or "JZ4"
    mH: int
    mS: int
    ct: int


def parse_dataset(dataset: str, is_signal: bool) -> DatasetInfo:
    dsid_match = re.search(r"\.(\d{6})\.", dataset)
    dsid = int(dsid_match.group(1)) if dsid_match else -1

    point = re.search(r"(mH(\d+)_mS(\d+)_ct(\d+))", dataset)
    if point:
        return DatasetInfo(
            dsid=dsid,
            is_signal=is_signal,
            tag=point.group(1),
            mH=int(point.group(2)),
            mS=int(point.group(3)),
            ct=int(point.group(4)),
        )

    jz = re.search(r"(JZ\d+)", dataset)
    return DatasetInfo(
        dsid=dsid,
        is_signal=is_signal,
        tag=jz.group(1) if jz else "unknown",
        mH=0,
        mS=0,
        ct=0,
    )


def jz_index(dataset: str) -> Optional[int]:
    """The JZ slice number for a background DID (e.g. 4 for '..._jj_JZ4...'),
    or None if the DID has no JZ tag."""
    m = re.search(r"JZ(\d+)", dataset)
    return int(m.group(1)) if m else None


def sanitize_for_filename(dataset: str) -> str:
    """Unique, filesystem-safe output stem per dataset."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", dataset)


# ------------------------------------------------------------------ planning


@dataclass
class PlanItem:
    """One dataset queued to be submitted to ServiceX and fetched."""

    name: str  # e.g. "0004_mH125_mS55_ct5320", unique key into ServiceX results
    index: int  # 1-based position among all requested datasets
    dataset: str
    is_signal: bool
    info: DatasetInfo
    output: Path


def build_fetch_plan(
    datasets: list[tuple[str, bool]], config: FetchConfig
) -> tuple[list[PlanItem], int]:
    """Plan each dataset's output path, skipping ones already fetched. Returns (plan, n_skipped)."""
    plan: list[PlanItem] = []
    n_skip = 0

    for i, (dataset, is_signal) in enumerate(datasets, 1):
        info = parse_dataset(dataset, is_signal)
        stem = sanitize_for_filename(dataset)
        output = config.output_dir / f"{stem}.parquet"
        first_chunk = config.output_dir / f"{stem}_000.parquet"

        if config.skip_existing and first_chunk.exists():
            n_skip += 1
            continue

        name = f"{i:04d}_{info.tag}"
        plan.append(
            PlanItem(
                name=name,
                index=i,
                dataset=dataset,
                is_signal=is_signal,
                info=info,
                output=output,
            )
        )

    return plan, n_skip
