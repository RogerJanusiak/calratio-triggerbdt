from dataclasses import dataclass, replace

import awkward as ak
import numpy as np
from servicex import Sample
from servicex import dataset as sx_dataset

from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from core.config import FetchConfig, parse_dataset
from core.processing import iter_chunks
from core.query import deliver_all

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


def get_full_query(jet_container: str = "AntiKt4EMTopoJets"):
    query = FuncADLQueryPHYS()
    query_preselection = query.Select(
        lambda e: TopLevelEvent(
            event_info=e.EventInfo("EventInfo"),
            jets=e.Jets(jet_container, calibrate=False).Where(
                lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV
            ),
            tracks=e.TrackParticles("InDetTrackParticles", calibrate=False),
            primary_vertices=e.Vertices("PrimaryVertices"),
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
        )
    )

    return query_preselection.Select(
        lambda e: {
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [j.getAttribute[cpp_float]("Timing") for j in e.jets],
            "jet_width": [j.getAttribute[cpp_float]("Width") for j in e.jets],
            "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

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
                Dataset=sx_dataset.Rucio(dataset, num_files=config.num_files_for(dataset)),
                Query=get_full_query(config.jet_container),
            )
        )
    return samples


def held_out_read_config(config: FetchConfig, all_events: bool) -> FetchConfig:
    """FetchConfig to read files under: uncapped for --all-events, capped at
    TEST_EVENT_STOP otherwise, so file reads stop once the window is filled."""
    return replace(config, max_events=None if all_events else TEST_EVENT_STOP)


def read_dataset_rows(files, read_config: FetchConfig, dataset: str, all_events: bool):
    """Read+window one dataset's already-delivered files into a single events
    array, or None if none of them fall in the held-out window."""
    chunks = []
    event_offset = 0
    for chunk in iter_chunks(files, read_config, dataset):
        event_idx = event_offset + np.arange(len(chunk))
        if all_events:
            keep = event_idx >= TEST_EVENT_START
        else:
            keep = (event_idx >= TEST_EVENT_START) & (event_idx < TEST_EVENT_STOP)
        if np.any(keep):
            chunks.append(chunk[keep])
        event_offset += len(chunk)
    return ak.concatenate(chunks) if chunks else None


def iter_data(config: FetchConfig, all_events: bool = False, on_dataset=None):
    """Yield (is_signal, rows) per dataset.

    Never touches the training events (event_idx < TEST_EVENT_START), either
    way. By default, only the held-out test window (event_idx TEST_EVENT_START
    to TEST_EVENT_STOP) is kept. With `all_events=True`, every file is read in
    full (max_events uncapped) and every event from TEST_EVENT_START onward is
    kept - the full-scale run, for the best statistics.

    `on_dataset`, if given, is called with each dataset's name right before
    it starts being fetched/scored - for driving a progress bar without this
    module needing to know anything about how one gets displayed.
    """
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
