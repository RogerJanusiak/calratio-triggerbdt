from dataclasses import dataclass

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

from calratiobdt.core.config import MISSING_JET_WIDTH, FetchConfig, parse_dataset
from calratiobdt.core.query import deliver_all, servicex_dataset, tdt_jet_passed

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
        )
        if is_signal:
            query_preselection = query_preselection.Where(lambda e: e.jets.Count() > 0)
        else:
            # Keep the weight of every background event, with empty object arrays on failure.
            query_preselection = query_preselection.Select(
                lambda e: TopLevelEvent(
                    event_info=e.event_info,
                    jets=e.jets,
                    tracks=e.tracks.Where(lambda t: e.jets.Count() > 0),
                    primary_vertices=e.primary_vertices,
                    truth_jets=e.truth_jets.Where(lambda j: e.jets.Count() > 0),
                    llps=e.llps,
                )
            )

    has_trigger = bool(trigger)
    has_width = config.input_format == "daod"

    if is_signal:
        return query_preselection.Select(
            lambda e: {
                "runNumber": e.event_info.runNumber(),
                "eventNumber": e.event_info.eventNumber(),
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
            "runNumber": e.event_info.runNumber(),
            "eventNumber": e.event_info.eventNumber(),
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "passedPreselection": e.jets.Count() > 0 if has_trigger else True,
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


def _weighted_efficiency(files, dataset, weight_branch, pass_branch):
    total = selected = 0.0
    for file in sorted(set(files), key=str):
        with uproot.open(file) as handle:
            tree = handle["atlas_xaod_tree"]
            if pass_branch not in tree:
                # Legacy scoring files contain only selected events.
                return None
            for batch in tree.iterate([weight_branch, pass_branch], library="np"):
                weights = batch[weight_branch]
                total += weights.sum(dtype=np.float64)
                selected += weights[batch[pass_branch].astype(bool)].sum(dtype=np.float64)
    if total <= 0:
        raise ValueError(f"No positive preselection denominator for {dataset}")
    return selected / total


def background_preselection_efficiencies(config: FetchConfig, scoring_files: dict) -> dict[str, float]:
    """Measure the selected fraction of generator weight before the held-out window."""
    trigger = config.active_trigger
    if not trigger:
        return dict.fromkeys(scoring_files, 1.0)

    efficiencies = {}
    missing = []
    jet_container = config.containers.jets
    for index, dataset in enumerate(config.background):
        if dataset not in scoring_files:
            continue
        if dataset in config.results_preselection_efficiencies:
            efficiencies[dataset] = float(config.results_preselection_efficiencies[dataset])
            continue
        efficiency = _weighted_efficiency(scoring_files[dataset], dataset, "mcEventWeight", "passedPreselection")
        if efficiency is not None:
            efficiencies[dataset] = efficiency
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
            efficiencies[dataset] = _weighted_efficiency(delivered[sample.Name], dataset, "weight", "passed")

    for dataset, efficiency in efficiencies.items():
        if not 0 <= efficiency <= 1:
            raise ValueError(f"Invalid weighted preselection efficiency {efficiency} for {dataset}")
    return efficiencies


def iter_data(config: FetchConfig, all_events: bool = True, on_dataset=None):
    results = deliver_all(build_samples(config), config)
    from calratiobdt.results.split import heldout_files, selected_batches

    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        name = dataset_name(i, info.tag)
        if on_dataset is not None:
            on_dataset(name)
        batches = [rows for file, entries in heldout_files(results[name], config.output_dir, dataset, all_events)
                   for rows in selected_batches(file, entries)]
        if batches:
            rows = ak.concatenate(batches)
            rows = ak.with_field(rows, info.dsid, "dsid")
            yield is_signal, ak.with_field(rows, info.tag, "tag")
