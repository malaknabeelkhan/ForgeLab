"""Data schemas: Simulation, AgentReport, SimulationType, CureHypothesis with JSON schema validation."""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

SIMULATION_PAYLOAD_JSON_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "phase": {"type": ["string", "integer"]},
        "intervention": {"type": "string"},
        "outcome_measures": {"type": "array", "items": {"type": "string"}},
        "enrollment": {"type": "integer", "minimum": 0},
        "results": {"type": "object"},
        "trial_id": {"type": "string"},
        "primary_endpoint": {"type": "string"},
        "n_patients": {"type": "integer"},
    },
    "additionalProperties": True,
}


def validate_payload_against_schema(payload: dict[str, Any]) -> list[str]:
    try:
        import jsonschema
        jsonschema.validate(instance=payload, schema=SIMULATION_PAYLOAD_JSON_SCHEMA)
        return []
    except ImportError:
        return []
    except Exception as e:
        return [str(e)]


class SimulationType(str, Enum):
    RETROSPECTIVE = "retrospective"
    BLINDED = "blinded"
    PROSPECTIVE = "prospective"


class LiteratureFrequency(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class B2BResearchIntelligence(BaseModel):
    """Pydantic model for B2B research intelligence synthesis."""
    intervention: str = Field(default="", description="The specific molecule, drug, or compound being studied.")
    target_pathway: str = Field(default="", description="The highly specific biological pathway or mechanism of action identified.")
    dosage_regimen: str = Field(default="", description="The hypothesized or observed concentration/schedule of the molecular intervention.")
    control_group: str = Field(default="", description="The suggested control for validating this pathway in a simulation.")
    observed_synergies: list[str] = Field(default_factory=list, description="List of observed biological synergies or interactions.")
    literature_frequency: LiteratureFrequency = Field(default=LiteratureFrequency.LOW, description="Frequency of this pathway appearing in literature.")
    verified_pmids: list[str] = Field(default_factory=list, description="List of PMIDs strictly pulled ONLY from the provided context.")
    nct_ids: list[str] = Field(default_factory=list, description="List of ClinicalTrials.gov NCT IDs identified in context.")
    molecule_class: str = Field(default="Bioactive Compound", description="The classification of the discovery (e.g., 'Small Molecule', 'Biological Pathway', 'Mechanism').")
    agent_logic_summary: str = Field(default="", description="Summary of the synthesis logic explaining how the AI connected the evidence.")
    
    # Internal routing metadata
    contributing_agents: list[str] = Field(default_factory=list)
    contributing_sims: list[str] = Field(default_factory=list)
    first_seen_ts: float = Field(default_factory=time.time)
    last_confirmed_ts: float = Field(default_factory=time.time)
    confirmation_count: int = 1

    @property
    def summary_str(self) -> str:
        """Short human-readable summary for display/logging."""
        return f"[{self.target_pathway}] ({self.literature_frequency.value}) - {len(self.observed_synergies)} synergies"


@dataclass
class Simulation:
    id: str
    type: SimulationType
    disease_or_focus: str
    payload: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    results_known: bool = True

    @property
    def phase(self) -> Optional[Any]: return self.payload.get("phase")
    @property
    def intervention(self) -> Optional[str]: return self.payload.get("intervention")
    @property
    def outcome_measures(self) -> list[str]: return self.payload.get("outcome_measures") or []
    @property
    def enrollment(self) -> Optional[int]: return self.payload.get("enrollment") or self.payload.get("n_patients")

    def to_dict(self) -> dict:
        return {"id": self.id, "type": self.type.value, "disease_or_focus": self.disease_or_focus,
                "payload": self.payload, "metadata": self.metadata, "results_known": self.results_known}


@dataclass
class AgentReport:
    agent_id: str
    simulation_id: str
    task: str
    findings: str
    improvements: list[str]
    new_data_found: list[dict]
    cure_solutions: list[dict]
    new_ideas: list[str]
    timestamp: str
    status: str = "ok"
    cell_errors: list[str] = field(default_factory=list)
    error_detail: Optional[str] = None
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"agent_id": self.agent_id, "simulation_id": self.simulation_id,
                "task": self.task, "findings": self.findings, "improvements": self.improvements,
                "new_data_found": self.new_data_found, "cure_solutions": self.cure_solutions,
                "new_ideas": self.new_ideas, "timestamp": self.timestamp, "status": self.status,
                "cell_errors": self.cell_errors, "error_detail": self.error_detail, "raw": self.raw}
