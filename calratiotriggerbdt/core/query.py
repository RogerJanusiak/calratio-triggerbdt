import ast
import logging
import re
import sys
from contextlib import contextmanager
from typing import Tuple, TypeVar

from func_adl import ObjectStream, func_adl_callable
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from servicex import Sample, ServiceXSpec, deliver
from servicex import dataset as sx_dataset

from calratiotriggerbdt.core.config import FetchConfig


def servicex_dataset(dataset: str, config: FetchConfig):
    num_files = config.num_files_for(dataset)
    files = config.file_lists.get(dataset)
    if files is None:
        return sx_dataset.Rucio(dataset, num_files=num_files)
    return sx_dataset.FileList(files[:num_files] if num_files else files)


class _DeliveryFailures(logging.Filter):
    """Collect ServiceX terminal status records before its console handlers render them."""

    failure_pattern = re.compile(r'Transform "([^"]+)" completed with failures: (\d+)/\d+ files failed\.(?:Will not cache\.)?')

    def __init__(self):
        super().__init__()
        self.failed = {}
        self.canceled = set()
        self.terminal_messages = set()

    def filter(self, record):
        message = record.getMessage()
        # The completion callback and asyncio can repeat the same terminal exception.
        if record.exc_info and str(record.exc_info[1]) in self.terminal_messages:
            return False

        if record.name != "servicex.query_core":
            return True
        failure = self.failure_pattern.fullmatch(message)
        if failure:
            self.terminal_messages.add(message)
            self.failed[failure[1]] = int(failure[2])
            return False
        cancellation = re.fullmatch(r'Request "([^"]+)" canceled: \d+/\d+ files completed', message)
        if cancellation:
            self.terminal_messages.add(f'Request "{cancellation[1]}" was canceled')
            self.canceled.add(cancellation[1])
            return False
        if message.partition("\n")[0] in self.terminal_messages:
            return False
        if self.failed and message.startswith(("A list of failed files is at ", "Transform Request id: ",
                                               "Will continue to download what is available")):
            return False
        return not any(message.startswith(f"More information of '{name}' ") for name in self.failed)


@contextmanager
def _summarize_delivery_failures():
    failures = _DeliveryFailures()
    loggers = [logging.getLogger(name) for name in ("servicex.query_core", "asyncio")]
    for logger in loggers:
        logger.addFilter(failures)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(failures)
        parts = []
        if failures.failed:
            files = sum(failures.failed.values())
            datasets = len(failures.failed)
            parts.append(f"{files} file{'s' if files != 1 else ''} failed across "
                         f"{datasets} dataset{'s' if datasets != 1 else ''}")
        if failures.canceled:
            datasets = len(failures.canceled)
            parts.append(f"{datasets} dataset{'s' if datasets != 1 else ''} canceled")
        if parts:
            print("ServiceX: " + ", ".join(parts) + ".", file=sys.stderr)


def deliver_all(
    samples: list[Sample], config: FetchConfig, *, fail_if_incomplete: bool = False, progress_bar="compact"
) -> dict:
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    with _summarize_delivery_failures():
        result = deliver(spec, progress_bar=progress_bar, fail_if_incomplete=fail_if_incomplete)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result


T = TypeVar("T")


def _add_decision_tool(s: ObjectStream[T]) -> ObjectStream[T]:
    return s.MetaData(
        {
            "metadata_type": "inject_code",
            "name": "trigger_decision_tool_hlt",
            "header_includes": [
                "TrigConfInterfaces/ITrigConfigTool.h",
                "TrigDecisionTool/TrigDecisionTool.h",
                "AsgTools/AnaToolHandle.h",
                "xAODBase/IParticleContainer.h",
                "xAODJet/Jet.h",
                "xAODJet/JetContainer.h",
            ],
            "private_members": [
                "asg::AnaToolHandle<TrigConf::ITrigConfigTool> m_trigConf;",
                "asg::AnaToolHandle<Trig::TrigDecisionTool> m_trigDec;",
            ],
            "instance_initialization": [
                'm_trigConf("TrigConf::xAODConfigTool/xAODConfigTool")',
                'm_trigDec("Trig::TrigDecisionTool/TrigDecisionTool")',
            ],
            "initialize_lines": [
                "ANA_CHECK (m_trigConf.initialize());",
                'ANA_CHECK (m_trigDec.setProperty("ConfigTool", m_trigConf.getHandle()));',
                'ANA_CHECK (m_trigDec.setProperty("TrigDecisionKey", "xTrigDecision"));',
                'ANA_CHECK(m_trigDec.setProperty("NavigationFormat", std::string("TrigComposite")));',
                'ANA_CHECK(m_trigDec.setProperty("HLTSummary", std::string("HLTNav_Summary_AODSlimmed")));',
                "ANA_CHECK (m_trigDec.initialize());",
            ],
            "link_libraries": ["TrigDecisionToolLib", "TrigConfInterfaces", "xAODJet"],
        }
    )


def _tdt_jet_passed_processor(
    s: ObjectStream[T], a: ast.Call
) -> Tuple[ObjectStream[T], ast.Call]:
    new_s = s.MetaData(
        {
            "metadata_type": "add_cpp_function",
            "name": "tdt_jet_passed",
            "include_files": ["TrigCompositeUtils/TrigCompositeUtils.h"],
            "arguments": ["trigger", "offline_object", "container"],
            "code": [
                "bool passed = false;",
                "if (m_trigDec->isPassed(trigger)) {",
                "std::vector<TrigCompositeUtils::LinkInfo<xAOD::JetContainer>> features_vector = m_trigDec->features<xAOD::JetContainer>(trigger, TrigDefs::Physics, container);",
                "double offline_eta = offline_object->eta();",
                "double offline_phi = offline_object->phi();",
                "for (const auto& linkInfo : features_vector) {",
                "if (!linkInfo.link.isValid()) continue;",
                "if (linkInfo.source == nullptr) continue;",
                'if (linkInfo.source->name() != "H") continue;',
                "const xAOD::Jet* jet = *(linkInfo.link);",
                "double deta = jet->eta() - offline_eta;",
                "double dphi = jet->phi() - offline_phi;",
                "while (dphi > M_PI) dphi -= 2*M_PI;",
                "while (dphi < -M_PI) dphi += 2*M_PI;",
                "double dR = std::sqrt(deta*deta + dphi*dphi);",
                "if (dR < 0.01) { passed = true; break; }",
                "}",
                "}",
            ],
            "result_name": "passed",
            "return_type": "bool",
        }
    )
    return (_add_decision_tool(new_s), a)


@func_adl_callable(_tdt_jet_passed_processor)
def tdt_jet_passed(trigger: str, offline_object: Jet_v1, container: str) -> bool: ...
