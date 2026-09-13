import asyncio
import logging
from typing import Optional
from dataclasses import dataclass

import xgboost as xgb

from servicex import Sample, ServiceXSpec
from servicex import dataset as sx_dataset
from servicex.expandable_progress import ExpandableProgress
from servicex.servicex_client import _build_datasets, _output_handler

from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from core.config import DatasetInfo, FetchConfig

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


def build_query(config: FetchConfig, is_signal: bool):
    """
    Build the func_adl query.

    Returns different query for signal vs background.
    """
    jet_c = config.jet_container

    query = FuncADLQueryPHYS()
    query_preselection = query.Select(
        lambda e: TopLevelEvent(
            event_info=e.EventInfo("EventInfo"),
            jets=e.Jets(jet_c, calibrate=False),
            tracks=e.TrackParticles("InDetTrackParticles", calibrate=False),
            llps=(
                e.TruthParticles("TruthBSMWithDecayParticles").Where(
                    lambda t: t.absPdgId() == 35
                )
            ),
            primary_vertices=e.Vertices("PrimaryVertices"),
        )
    ).Where(lambda e: e.jets.Count() > 0)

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
                "jet_width": [j.getAttribute[cpp_float]("Width") for j in e.jets],
                "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
                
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
                e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                for t in e.tracks
            ],
        }
    )


def build_sample(name: str, dataset: str, is_signal: bool, config: FetchConfig) -> Sample:
    """Build the ServiceX Sample for one dataset, with the query and num_files set."""
    return Sample(
        Name=name,
        Dataset=sx_dataset.Rucio(dataset, num_files=config.num_files_for(dataset)),
        Query=build_query(config, is_signal),
    )


class _AggregatingProgress(ExpandableProgress):
    """
    Fixes a servicex bug in overall_progress aggregation: query_core.py right-
    pads each dataset's "Download" task title to match *that dataset's own*
    "<title>: Transform" length, so the padded string is different per
    dataset. ExpandableProgress only normalizes titles ending in "Transform"
    into one shared bucket; it never normalizes "Download" the same way, so
    the Download bucket only ever sums tasks whose padding happens to match -
    the overall bar's total/completed jumps between different dataset
    subsets instead of summing all of them. Stripping the padding before it
    reaches the bucketing logic fixes it (harmless no-op for "Transform",
    which was never padded).
    """

    def add_task(self, param, start, total):
        return super().add_task(param.strip(), start, total)

    def update(self, task_id, task_type, total=None, completed=None, **fields):
        return super().update(task_id, task_type.strip(), total=total, completed=completed, **fields)

    def advance(self, task_id, task_type):
        return super().advance(task_id, task_type.strip())


async def _deliver_all_async(samples: list[Sample], config: FetchConfig) -> dict:
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    datasets = await _build_datasets(
        spec, config_path=None, servicex_name=None, fail_if_incomplete=True, cache_dir=None
    )

    with _AggregatingProgress(display_progress=True, overall_progress=True) as progress:
        results = await asyncio.gather(
            *(
                d.submit_and_download(signed_urls_only=False, expandable_progress=progress)
                for d in datasets
            ),
            return_exceptions=True,
        )

    return _output_handler(spec, datasets, results)


def deliver_all(samples: list[Sample], config: FetchConfig) -> dict:
    """
    Submit every dataset's Sample concurrently, aggregating one Transform bar
    and one Download bar across the whole batch.

    This bypasses servicex.deliver()'s public API (which only exposes a
    progress_bar= enum, no way to inject our own aggregator) and calls its
    private internals (_build_datasets, submit_and_download) directly, using
    our own correctly-configured ExpandableProgress(overall_progress=True).

    Why: servicex's own progress_bar="compact" silently no-ops for local-file
    delivery (what we use) - only its URL-signing delivery path actually
    aggregates. Query.as_files_async always re-wraps the shared progress
    tracker in a fresh, non-aggregating ExpandableProgress, so "compact" still
    renders one Transform/Download bar pair per sample. Calling
    submit_and_download directly (which as_files_async just thinly wraps)
    skips that broken re-wrap.

    This couples us to servicex's private API - a future servicex release
    could change or remove these functions with no deprecation warning.
    """
    result = asyncio.run(_deliver_all_async(samples, config))
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result