"""
Meta-agents: specialised agents the General Agent hands off complex tasks to.
  LiteratureSynthesisAgent — synthesises reports into literature summaries
  SyntheticDesignAgent    — designs new simulation experiments
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..llm import get_shared_llm

logger = logging.getLogger(__name__)


# ── Base ──────────────────────────────────────────────────────────────────────

@dataclass
class MetaTaskResult:
    meta_agent_id: str
    success: bool
    output: str
    data: dict[str, Any]


class BaseMetaAgent(ABC):
    @property
    @abstractmethod
    def meta_agent_id(self) -> str: ...

    @abstractmethod
    def run(self, context: dict[str, Any]) -> MetaTaskResult: ...


# ── Shared LLM helper ─────────────────────────────────────────────────────────

def _get_llm():
    return get_shared_llm()


# ── Literature Synthesis ──────────────────────────────────────────────────────

class LiteratureSynthesisAgent(BaseMetaAgent):
    """Synthesises simulation reports into a literature-style summary."""

    @property
    def meta_agent_id(self) -> str:
        return "literature_synthesis"

    def run(self, context: dict[str, Any]) -> MetaTaskResult:
        reports = context.get("reports", [])
        if not reports:
            return MetaTaskResult(self.meta_agent_id, True, "Insufficient verified literature found for this query.", {})
        try:
            llm = _get_llm()
            
            # --- Build the [SOURCE_CONTEXT] ---
            # Collect all unique PubMed snippets found by all agents in this cycle
            seen_pmids = set()
            source_context_parts = []
            for r in reports:
                for d in r.get("new_data_found", []):
                    if isinstance(d, dict) and d.get("pmid") and d["pmid"] not in seen_pmids:
                        seen_pmids.add(d["pmid"])
                        snippet = f"[PMID: {d['pmid']}] Title: {d.get('title')}\nAbstract: {d.get('snippet', d.get('abstract', ''))[:1000]}"
                        source_context_parts.append(snippet)
            
            source_context_str = "\n\n".join(source_context_parts) if source_context_parts else "No direct PubMed abstracts in current batch."

            prompt = (
                "ACT AS: Lead Biomedical Data Architect & Scientific Communications Director for ForgeLab Bio-Intelligence.\n\n"
                "MISSION: Synthesize the provided [SOURCE_CONTEXT] into a single Strategic Intelligence JSON payload.\n\n"
                "[SOURCE_CONTEXT]:\n"
                f"{source_context_str}\n\n"
                "STRICT OPERATIONAL CONSTRAINTS (Zero-Trust Protocol):\n"
                "1. The Context Lock: You are STRICTLY FORBIDDEN from using any knowledge outside of the [SOURCE_CONTEXT]. If the context is empty or insufficient, return an empty 'cures' list and a 'syntheses' entry stating 'Insufficient verified literature found for this query.'\n"
                "2. Citation Integrity: Every technical claim in the 'syntheses' array must be immediately followed by its specific PubMed ID in parentheses, e.g., (PMID: 12345678). You are PROHIBITED from generating any 8-digit number that does not appear in the [SOURCE_CONTEXT].\n"
                "3. CoT Scratchpad: You MUST use the 'reasoning' field to perform a step-by-step analysis of the pathways. Reason out the 'agent_logic_summary' and 'target_pathway' for each intervention BEFORE mapping them to the final JSON keys.\n"
                "4. Prevent Empty Fields: Do NOT leave 'target_pathway' or 'agent_logic_summary' blank. If a pathway is not clear, reason it out or exclude the entry.\n"
                "5. Dynamic Confidence Scoring: Calculate a 'confidence' float between 0.1 and 0.9 based on:\n"
                "   - 0.9: Human Clinical Trials (RCTs)\n"
                "   - 0.7: In-Vivo (Animal) studies\n"
                "   - 0.5: In-Vitro (Cell) studies\n"
                "   - 0.1: In-Silico/AI-predicted models.\n"
                "   Scale this value based on the evidence strength and the 'confirmation_count'.\n"
                "6. Prevent Truncation: Ensure every string in the 'syntheses' array is a complete, well-formed paragraph ending in a period (.). NEVER cut off mid-sentence.\n"
                "7. The 'Cure' Ban: Do NOT use the words 'Cure', 'Treatment', or 'Patient'. Use 'Observation', 'Molecular Intervention', and 'Target Population'.\n\n"
                "OUTPUT ONLY VALID JSON:\n"
                "{\n"
                "  'reasoning': 'Detailed chain-of-thought analysis of findings',\n"
                "  'cures': [\n"
                "    {\n"
                "      'target_pathway': 'Specific molecular pathway/mechanism',\n"
                "      'agent_logic_summary': 'Technical mechanism of action summary',\n"
                "      'confidence': 0.0,\n"
                "      'evidence_type': 'in_silico|in_vitro|in_vivo|clinical_trial|unverified_speculation',\n"
                "      'confirmation_count': 1,\n"
                "      'verified_pmids': ['8-digit integers only']\n"
                "    }\n"
                "  ],\n"
                "  'syntheses': [\n"
                "    'Paragraph 1 of high-level strategic analysis with citations (PMID: 12345678)...',\n"
                "    'Paragraph 2...'\n"
                "  ]\n"
                "}"
            )

            resp = llm.complete(
                prompt=prompt,
                system="You are the ForgeLab Master Synthesis Agent. Output ONLY valid JSON according to the Strategic Intelligence schema.",
                max_tokens=2048,
                task_name="master_strategic_synthesis",
                simulation_id="general",
                disease="aging",
                expect_json=True,
                model="llama-3.3-70b-versatile",
            )
            
            # --- Validation Gateway ---
            from ..utils.validation import validate_clinical_json
            from ..utils.llm_json import parse_llm_json_safe
            
            parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else resp
            validated = validate_clinical_json(parsed)
            
            return MetaTaskResult(self.meta_agent_id, True, json.dumps(validated),
                                  {"synthesis_data": validated, "report_count": len(reports)})
        except Exception as e:
            logger.warning("LiteratureSynthesisAgent failed: %s", e)
            return MetaTaskResult(self.meta_agent_id, False, str(e), {})


# ── Synthetic Design ──────────────────────────────────────────────────────────

class SyntheticDesignAgent(BaseMetaAgent):
    """Proposes new simulation designs based on aggregated knowledge."""

    @property
    def meta_agent_id(self) -> str:
        return "synthetic_design"

    def run(self, context: dict[str, Any]) -> MetaTaskResult:
        reports        = context.get("reports", [])
        knowledge_cures = context.get("knowledge_cures", [])
        try:
            llm = _get_llm()
            from ..utils.llm_json import parse_llm_json_safe  # FIX: relative import, not absolute
            prompt = (
                "Given these cure findings and report context, propose 1-2 new simulation designs "
                "that would best advance the aging-cure goal.\n"
                f"Cure highlights: {knowledge_cures[:10]}\n"
                f"Report count: {len(reports)}\n"
                'Return ONLY JSON: {"designs": [{"disease_or_focus": "...", "phase": 2, "intervention": "..."}]}'
            )
            resp = llm.complete(
                prompt=prompt,
                system="You are a synthetic design meta-agent. Output only valid JSON.",
                max_tokens=512,
                task_name="synthetic_design",
                simulation_id="general",
                disease="aging",
                expect_json=True,
            )
            parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else resp
            designs = parsed.get("designs", []) if isinstance(parsed, dict) else []
            return MetaTaskResult(self.meta_agent_id, True, json.dumps(designs), {"designs": designs})
        except Exception as e:
            logger.warning("SyntheticDesignAgent failed: %s", e)
            return MetaTaskResult(self.meta_agent_id, False, str(e), {"designs": []})
