from dataclasses import dataclass, replace

import awkward as ak
import numpy as np
import uproot
from servicex import Sample

from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from core.trigger import tdt_jet_passed
from core.config import MISSING_JET_WIDTH, FetchConfig, parse_dataset
from core.processing import file_num_entries, iter_chunks
from core.query import deliver_all, servicex_dataset

TEST_EVENT_START = 10_000
TEST_EVENT_STOP = 20_000

MIN_JET_PT_GEV = 30.0
TRACK_JET_DR_CUT = 0.41


@dataclass
class TopLevelEvent:
    event_info: EventInfo_v1
    jets: FADLStream[Jet_v1]
    tracks: FADLStream[TrackParticle_v1]
    primary_vertices: FADLStream[Vertex_v1]
    truth_jets: FADLStream[Jet_v1]
    llps: FADLStream[TruthParticle_v1]


def get_full_query(config: FetchConfig, is_signal: bool = False):
    containers = config.containers
    query = FuncADLQueryPHYS()
    query_preselection = query.Select(
        lambda e: TopLevelEvent(
            event_info=e.EventInfo("EventInfo"),
            jets=e.Jets(containers.jets, calibrate=False).Where(
                lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV
            ),
            tracks=e.TrackParticles(containers.tracks, calibrate=False),
            primary_vertices=e.Vertices(containers.primary_vertices),
            truth_jets=e.Jets(containers.truth_jet_source, calibrate=False).Where(
                lambda j: j.pt() >= containers.truth_jet_pt_floor
            ),
            llps=(
                e.TruthParticles(containers.llps).Where(
                    lambda t: t.absPdgId() == 35
                )
            ),
        )
    )

    query_preselection = query_preselection.Select(
        lambda e: TopLevelEvent(
            event_info=e.event_info,
            jets=e.jets,
            tracks=e.tracks.Where(
                lambda t: e.jets.Where(
                    lambda j: j.p4().DeltaR(t.p4(), False) < TRACK_JET_DR_CUT
                ).Count()
                > 0
            ),
            primary_vertices=e.primary_vertices,
            truth_jets=e.truth_jets,
            llps=e.llps,
        )
    )

    trigger = config.active_trigger
    if trigger:
        jet_c = containers.jets
        query_preselection = query_preselection.Select(
            lambda e: TopLevelEvent(
                event_info=e.event_info,
                jets=e.jets.Where(lambda j: tdt_jet_passed(trigger, j, jet_c)),
                tracks=e.tracks,
                primary_vertices=e.primary_vertices,
                truth_jets=e.truth_jets,
                llps=e.llps,
            )
        ).Where(lambda e: e.jets.Count() > 0)

    # HLT jets have no Width attribute; it is written as MISSING_JET_WIDTH (-> NaN in build_jets).
    has_width = config.input_format == "daod"

    if is_signal:
        return query_preselection.Select(
            lambda e: {
                "mcEventWeight": e.event_info.mcEventWeight(0),
                "mu": e.event_info.averageInteractionsPerCrossing(),

                "jet_pt": [j.pt() / 1000.0 for j in e.jets],
                "jet_eta": [j.eta() for j in e.jets],
                "jet_phi": [j.phi() for j in e.jets],
                "jet_timing": [j.getAttribute[cpp_float]("Timing") for j in e.jets],
                "jet_width": [j.getAttribute[cpp_float]("Width") if has_width else MISSING_JET_WIDTH for j in e.jets],
                "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
            
                "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

                "llp_pt": [p.pt() / 1000.0 for p in e.llps],
                "llp_eta": [p.eta() for p in e.llps],
                "llp_phi": [p.phi() for p in e.llps],
                "llp_Lxy": [
                    p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps
                ],

                "track_pt": [t.pt() / 1000.0 for t in e.tracks],
                "track_eta": [t.eta() for t in e.tracks],
                "track_phi": [t.phi() for t in e.tracks],
                "track_d0": [t.d0() for t in e.tracks],
                "track_z0": [t.z0() for t in e.tracks],
                "track_theta": [t.theta() for t in e.tracks],
                "track_qOverP": [t.qOverP() for t in e.tracks],
                "track_vz": [t.vz() for t in e.tracks],
                "track_pv_z": [
                    (
                        e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                        if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                        else -999.0
                    )
                    for t in e.tracks
                ],
            }
        )

    return query_preselection.Select(
        lambda e: {
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [j.getAttribute[cpp_float]("Timing") for j in e.jets],
            "jet_width": [j.getAttribute[cpp_float]("Width") if has_width else MISSING_JET_WIDTH for j in e.jets],
            "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
            
            "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

            "track_pt": [t.pt() / 1000.0 for t in e.tracks],
            "track_eta": [t.eta() for t in e.tracks],
            "track_phi": [t.phi() for t in e.tracks],
            "track_d0": [t.d0() for t in e.tracks],
            "track_z0": [t.z0() for t in e.tracks],
            "track_theta": [t.theta() for t in e.tracks],
            "track_qOverP": [t.qOverP() for t in e.tracks],
            "track_vz": [t.vz() for t in e.tracks],
            "track_pv_z": [
                (
                    e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                    if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                    else -999.0
                )
                for t in e.tracks
            ],
        }
    )


def dataset_name(index: int, tag: str) -> str:
    return f"{index:04d}_{tag}"


def build_samples(config: FetchConfig) -> list[Sample]:
    samples = []
    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        samples.append(
            Sample(
                Name=dataset_name(i, info.tag),
                Dataset=servicex_dataset(dataset, config),
                Query=get_full_query(config, info.is_signal),
            )
        )
    return samples


def background_preselection_efficiencies(config: FetchConfig, datasets: list[str]) -> dict[str, float]:
    """Estimate P(seed and matched jet >= 30 GeV) before the held-out row cut.

    Existing scoring deliveries omit rejected events. Keep their query/cache
    intact and request only the two scalars needed for missing efficiencies.
    """
    trigger = config.active_trigger
    if not trigger:
        return dict.fromkeys(datasets, 1.0)

    efficiencies = {}
    missing = []
    jet_container = config.containers.jets
    for index, dataset in enumerate(config.background):
        if dataset not in datasets:
            continue
        if dataset in config.results_preselection_efficiencies:
            efficiencies[dataset] = float(config.results_preselection_efficiencies[dataset])
            continue
        query = FuncADLQueryPHYS().Select(lambda e: {
            "weight": e.EventInfo("EventInfo").mcEventWeight(0),
            "passed": e.Jets(jet_container, calibrate=False)
                .Where(lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV)
                .Where(lambda j: tdt_jet_passed(trigger, j, jet_container)).Count() > 0,
        })
        sample = Sample(Name=f"preselection_{index}", Dataset=servicex_dataset(dataset, config), Query=query)
        missing.append((dataset, sample))

    if missing:
        print(f"Measuring preselection efficiency for {len(missing)} background dataset(s) with ServiceX")
        delivered = deliver_all([s for _, s in missing], config, fail_if_incomplete=True, progress_bar="none")
        for dataset, sample in missing:
            total = selected = 0.0
            for file in delivered[sample.Name]:
                with uproot.open(file) as handle:
                    tree = handle["atlas_xaod_tree"]
                    for batch in tree.iterate(["weight", "passed"], library="np"):
                        weights = batch["weight"]
                        total += weights.sum(dtype=np.float64)
                        selected += weights[batch["passed"].astype(bool)].sum(dtype=np.float64)
            if total <= 0:
                raise ValueError(f"No positive preselection denominator for {dataset}")
            efficiencies[dataset] = selected / total

    for dataset, efficiency in efficiencies.items():
        if not 0 <= efficiency <= 1:
            raise ValueError(f"Invalid weighted preselection efficiency {efficiency} for {dataset}")
    return efficiencies


def held_out_read_config(config: FetchConfig, all_events: bool) -> FetchConfig:
    """FetchConfig to read files under: uncapped for --all-events, capped at
    TEST_EVENT_STOP otherwise, so file reads stop once the window is filled."""
    return replace(config, max_events=None if all_events else TEST_EVENT_STOP)


def iter_windowed_chunks(files, read_config: FetchConfig, dataset: str, all_events: bool):
    """Yield one dataset's already-delivered files' rows, one file at a time,
    windowed down to the held-out test window (or every event from
    TEST_EVENT_START onward if `all_events`). Yields (file_number, rows)."""
    event_offset = 0
    for file_number, chunk in enumerate(iter_chunks(files, read_config, dataset), 1):
        event_idx = event_offset + np.arange(len(chunk))
        if all_events:
            keep = event_idx >= TEST_EVENT_START
        else:
            keep = (event_idx >= TEST_EVENT_START) & (event_idx < TEST_EVENT_STOP)
        event_offset += len(chunk)
        if np.any(keep):
            yield file_number, chunk[keep]


def iter_windowed_files(files, all_events: bool):
    """Work out one dataset's held-out window at file granularity, from file
    metadata alone - no file's actual data is read. Yields (file_number,
    file, event_offset, total_files) for the files that overlap the window."""
    kept: list[tuple] = []
    offset = 0
    boundary_crossed = False

    for file in files:
        if boundary_crossed:
            # Wholly inside the window - see the all_events note above.
            # Never opened here, and no real offset needed.
            kept.append((file, TEST_EVENT_START))
            continue

        file_start = offset
        file_stop = offset + file_num_entries(file)
        offset = file_stop

        if file_stop <= TEST_EVENT_START:
            continue  # entirely before the window

        if not all_events and file_start >= TEST_EVENT_STOP:
            break  # entirely past it, and so is every later file

        kept.append((file, file_start))

        if all_events:
            boundary_crossed = True
        elif file_stop >= TEST_EVENT_STOP:
            break  # window fully covered

    total_files = len(kept)
    for file_number, (file, file_start) in enumerate(kept, 1):
        yield file_number, file, file_start, total_files


EVENTS_PER_BATCH = 5_000


def _window_mask(rows, event_offset: int, all_events: bool):
    """The held-out window mask for `rows`, whose first event sits at
    `event_offset` in the dataset's overall numbering - or None when the
    whole batch is inside the window and no mask is needed."""
    last_idx = event_offset + len(rows) - 1
    if event_offset >= TEST_EVENT_START and (all_events or last_idx < TEST_EVENT_STOP):
        # Wholly inside: masking would rebuild every jagged branch just to
        # hand back what we already have.
        return None
    event_idx = event_offset + np.arange(len(rows))
    if all_events:
        return event_idx >= TEST_EVENT_START
    return (event_idx >= TEST_EVENT_START) & (event_idx < TEST_EVENT_STOP)


def iter_windowed_batches(file, event_offset: int, all_events: bool, events_per_batch=EVENTS_PER_BATCH):
    """Read one file in event batches, yielding each batch's windowed rows,
    so peak memory follows `events_per_batch` rather than file size."""
    with uproot.open(file) as handle:  # type: ignore
        tree = handle["atlas_xaod_tree"]
        # events_per_batch=None means "the whole file in one go" - only used
        # by read_windowed_file, which exists for callers that genuinely
        # want it materialized.
        batches = ([tree.arrays()] if events_per_batch is None
                   else tree.iterate(step_size=events_per_batch))
        seen = 0
        for rows in batches:
            keep = _window_mask(rows, event_offset + seen, all_events)
            seen += len(rows)
            if keep is None:
                if len(rows):
                    yield rows
            elif np.any(keep):
                yield rows[keep]


def read_windowed_file(file, event_offset: int, all_events: bool):
    """Read one file whole and apply the held-out window mask, given the
    event_offset iter_windowed_files worked out for it. Returns None if
    nothing in this file survives the mask."""
    batches = list(iter_windowed_batches(file, event_offset, all_events, events_per_batch=None))
    return ak.concatenate(batches) if batches else None


def read_dataset_rows(files, read_config: FetchConfig, dataset: str, all_events: bool):
    """Read+window one dataset's already-delivered files into a single events
    array, or None if none of them fall in the held-out window."""
    chunks = [rows for _file_number, rows in iter_windowed_chunks(files, read_config, dataset, all_events)]
    return ak.concatenate(chunks) if chunks else None


def iter_data(config: FetchConfig, all_events: bool = False, on_dataset=None):
    """Yield (is_signal, rows) per dataset, held-out test window only unless
    `all_events` is set. `on_dataset`, if given, is called with each
    dataset's name as it starts being fetched/scored."""
    results = deliver_all(build_samples(config), config)
    read_config = held_out_read_config(config, all_events)

    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        name = dataset_name(i, info.tag)
        if on_dataset is not None:
            on_dataset(name)
        try:
            rows = read_dataset_rows(results[name], read_config, dataset, all_events)
        except Exception as exc:
            print(f"skipping {name}: {exc}")
            continue

        if rows is None:
            print(f"skipping {name}: no events{'' if all_events else ' in the test window'}")
            continue

        rows = ak.with_field(rows, info.dsid, "dsid")
        rows = ak.with_field(rows, info.tag, "tag")
        yield is_signal, rows
