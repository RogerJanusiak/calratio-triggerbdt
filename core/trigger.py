"""Trigger-decision-tool helper for AOD fetches.

Copied from calratioemulation/utils.py (that package isn't a dependency of this
one). ``tdt_jet_passed(trigger, jet, container)`` is True when ``jet`` matches
(dR < 0.01) an HLT jet that fired ``trigger``. Only meaningful on AODs, which
carry the HLT navigation; DAODs don't.
"""

import ast
from typing import Tuple, TypeVar

from func_adl import ObjectStream, func_adl_callable
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1

T = TypeVar("T")


def _add_decision_tool(s: ObjectStream[T]) -> ObjectStream[T]:
    "Add code block for a decision tool initialization"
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
