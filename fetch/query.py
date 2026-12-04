import logging
from typing import Optional
from dataclasses import dataclass

import xgboost as xgb

from servicex import Sample

from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from core.config import MISSING_JET_WIDTH, DatasetInfo, FetchConfig
from core.query import deliver_all, servicex_dataset
from core.trigger import tdt_jet_passed

def load_track_model(model_path) -> xgb.Booster:
    logging.info(f"Loading track-pileup model from {model_path}")
    model = xgb.Booster()
    model.load_model(str(model_path))
    return model


@dataclass
class TopLevelEvent:
    """ Dataclass allowing easier ServiceX query creation. """
    event_info: EventInfo_v1
    jets: FADLStream[Jet_v1]
    tracks: FADLStream[TrackParticle_v1]
    llps: FADLStream[TruthParticle_v1]
    primary_vertices: FADLStream[Vertex_v1]
    truth_jets: FADLStream[Jet_v1]


def build_query(config: FetchConfig, is_signal: bool):
    """Build the func_adl query - different for signal vs background."""
    c = config.containers

    query = FuncADLQueryPHYS()
    query_preselection = query.Select(
        lambda e: TopLevelEvent(
            event_info=e.EventInfo("EventInfo"),
            jets=e.Jets(c.jets, calibrate=False),
            tracks=e.TrackParticles(c.tracks, calibrate=False),
            llps=(
                e.TruthParticles(c.llps).Where(
                    lambda t: t.absPdgId() == 35
                )
            ),
            primary_vertices=e.Vertices(c.primary_vertices),
            truth_jets=e.Jets(c.truth_jet_source, calibrate=False).Where(
                lambda j: j.pt() >= c.truth_jet_pt_floor
            ),
        )
    )

    trigger = config.active_trigger
    if trigger:
        jet_c = c.jets
        query_preselection = query_preselection.Select(
            lambda e: TopLevelEvent(
                event_info=e.event_info,
                jets=e.jets.Where(lambda j: tdt_jet_passed(trigger, j, jet_c)),
                tracks=e.tracks,
                llps=e.llps,
                primary_vertices=e.primary_vertices,
                truth_jets=e.truth_jets,
            )
        ).Where(lambda e: e.jets.Count() > 0)

    # HLT jets have no Width attribute (see core/processing.build_jets).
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
                "llp_Lz": [
                    p.decayVtx().z() if p.hasDecayVtx() else 0.0 for p in e.llps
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
                    e.primary_vertices.Where(lambda v: v.vertexType() == 1)
                    .First()
                    .z()
                    for t in e.tracks
                ],
            }
        )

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

            "track_pt": [t.pt() / 1000.0 for t in e.tracks],
            "track_eta": [t.eta() for t in e.tracks],
            "track_phi": [t.phi() for t in e.tracks],
            "track_d0": [t.d0() for t in e.tracks],
            "track_z0": [t.z0() for t in e.tracks],
            "track_theta": [t.theta() for t in e.tracks],
            "track_qOverP": [t.qOverP() for t in e.tracks],
            "track_vz": [t.vz() for t in e.tracks],
            "track_pv_z": [
                e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                for t in e.tracks
            ],
        }
    )


def build_sample(name: str, dataset: str, is_signal: bool, config: FetchConfig) -> Sample:
    """Build the ServiceX Sample for one dataset, with the query and num_files set."""
    return Sample(
        Name=name,
        Dataset=servicex_dataset(dataset, config),
        Query=build_query(config, is_signal),
    )

