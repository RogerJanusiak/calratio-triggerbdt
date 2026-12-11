"""YAML configuration for the trackless-QCD veto BDT training fetch."""

import re
from dataclasses import dataclass, field, replace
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


@dataclass(frozen=True)
class InputContainers:
    """xAOD container names to read for one input format."""

    jets: str
    tracks: str
    llps: str  # truth particle container the LLPs (|pdgId| 35) are taken from
    primary_vertices: str = "PrimaryVertices"
    # Hard-scatter truth-jet container. None when the input has none (the HLT-only
    # AOD carries just InTime/OutOfTimeAntiKt4TruthJets, which are pileup jets).
    truth_jets: Optional[str] = TRUTH_JET_CONTAINER

    @property
    def truth_jet_source(self) -> str:
        """Container the truth-jet stream is read from. Without a truth-jet container
        this is the reco jets, which truth_jet_pt_floor then empties."""
        return self.truth_jets or self.jets

    @property
    def truth_jet_pt_floor(self) -> float:
        """pt floor (MeV) applied to the truth-jet stream: keeps every real truth jet,
        and keeps none of the stand-in jets, so truth_jet_pt is [] on every event."""
        return -1.0 if self.truth_jets else 1.0e30


# "daod": offline containers in DAOD_LLP1. "aod": the HLT containers, as used by
# calratioemulation/queries.py.
INPUT_CONTAINERS: dict[str, InputContainers] = {
    "daod": InputContainers(
        jets="AntiKt4EMTopoJets",
        tracks="InDetTrackParticles",
        llps="TruthBSMWithDecayParticles",
    ),
    "aod": InputContainers(
        jets="HLT_AntiKt4EMTopoJets_subjesIS",
        tracks="HLT_IDTrack_FS_FTF",
        llps="TruthParticles",
        truth_jets=None,
    ),
}
INPUT_FORMATS = tuple(INPUT_CONTAINERS)
DEFAULT_INPUT_FORMAT = "aod"
DEFAULT_AOD_TRIGGER = "HLT_j0_L1jJ160"
# HLT jets carry no Width attribute, so AOD queries write this in its place and
# core.processing.build_jets turns it into NaN (xgboost reads NaN as missing).
MISSING_JET_WIDTH = -999.0


def normalize_input_format(value: str) -> str:
    """Lower-case and validate an input format ("aod" or "daod")."""
    fmt = str(value).strip().lower()
    if fmt not in INPUT_CONTAINERS:
        raise ValueError(
            f"Unknown input_format {value!r}; expected one of {', '.join(INPUT_FORMATS)}"
        )
    return fmt

# Top-level keys load_config handles specially, not plain FetchConfig fields.
_SPECIAL_KEYS = {"samples", "num_files_overrides", "signal", "background", "file_lists", "file_lists_file"}


@dataclass
class FetchConfig:
    """Everything needed to fetch veto-BDT training data for one run."""

    output_dir: Path = DEFAULT_OUTPUT_DIR
    signal: list[str] = field(default_factory=list)
    background: list[str] = field(default_factory=list)

    # --- selection: which events and objects are kept for training ---
    input_format: str = DEFAULT_INPUT_FORMAT  # "daod" (offline) or "aod" (HLT containers)
    # AOD only: keep only events/jets from this HLT trigger (DAODs carry no HLT
    # navigation, so it is ignored there). Set to null/"" to disable.
    trigger: Optional[str] = DEFAULT_AOD_TRIGGER
    jet_container: Optional[str] = None  # overrides the input_format's jet container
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

    # Explicit file URLs per dataset DID, bypassing ServiceX's Rucio lookup for
    # those datasets (see `servicex_dataset` in core/query.py). Useful when
    # ServiceX would otherwise pick a replica it cannot read (e.g. an https-only
    # site); list the readable `root://` URLs here instead.
    file_lists: dict[str, list[str]] = field(default_factory=dict)

    # --- background cross-section normalization (see samples.yaml) ---
    luminosity_fb: float = 1.0
    background_xsec: dict[int, dict] = field(default_factory=dict)

    # Optional measured efficiencies for the results AOD preselection, by DID.
    results_preselection_efficiencies: dict[str, float] = field(default_factory=dict)

    track_model: Path = DEFAULT_MODEL_PATH
    ignore_cache: bool = False
    skip_existing: bool = True

    def __post_init__(self):
        self.input_format = normalize_input_format(self.input_format)

    @property
    def containers(self) -> InputContainers:
        """Containers to read for input_format (jet_container, if set, overrides the jets)."""
        base = INPUT_CONTAINERS[self.input_format]
        if self.jet_container:
            return replace(base, jets=self.jet_container)
        return base

    @property
    def active_trigger(self) -> Optional[str]:
        """The trigger to filter on: `trigger` for AODs, None for DAODs."""
        return (self.trigger or None) if self.input_format == "aod" else None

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


def _load_file_lists(raw: dict, config_path: Path) -> dict[str, list[str]]:
    """Explicit per-dataset file URLs: the inline `file_lists:` mapping, merged
    over a JSON `{did: [url, ...]}` file named by `file_lists_file:` (resolved
    relative to the config file)."""
    file_lists: dict[str, list[str]] = {}
    list_file = raw.get("file_lists_file")
    if list_file:
        import json

        file_path = Path(list_file)
        if not file_path.is_absolute():
            file_path = config_path.parent / file_path
        file_lists.update(json.loads(file_path.read_text()))
    file_lists.update(raw.get("file_lists", {}) or {})
    return {str(did): [str(url) for url in urls] for did, urls in file_lists.items()}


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

    file_lists = _load_file_lists(raw, path)

    return FetchConfig(
        signal=signal,
        background=background,
        num_files_overrides=raw.get("num_files_overrides", {}) or {},
        file_lists=file_lists,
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


# JZ0 is dsid 801165; user-produced containers carry no dsid in their name.
JZ_BASE_DSID = 801165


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
    if jz and dsid == -1:
        dsid = JZ_BASE_DSID + int(jz.group(1)[2:])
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
