"""Load Simulation objects from JSON files in simulations/ directory."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator, Optional

from .schemas import Simulation, SimulationType, validate_payload_against_schema

logger = logging.getLogger(__name__)


def get_simulations_dir(base_path: Optional[Path] = None) -> Path:
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent.parent
    return base_path / "simulations"


def load_simulation_from_file(path: Path, validate: bool = True) -> Simulation:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    payload = data.get("payload", data)
    if validate:
        issues = validate_payload_against_schema(payload)
        if issues:
            data.setdefault("metadata", {})["_validation_issues"] = issues
    return Simulation(
        id=data.get("id", path.stem),
        type=SimulationType(data.get("type", "retrospective")),
        disease_or_focus=data.get("disease_or_focus", "aging"),
        payload=payload,
        metadata=data.get("metadata", {}),
        results_known=data.get("results_known", True),
    )


def load_all_simulations(base_path: Optional[Path] = None, validate: bool = True) -> list[Simulation]:
    sim_dir = get_simulations_dir(base_path)
    sim_dir.mkdir(parents=True, exist_ok=True)
    out: list[Simulation] = []
    for p in sorted(sim_dir.glob("*.json")):
        try:
            out.append(load_simulation_from_file(p, validate=validate))
        except Exception as e:
            logger.warning("Failed to load %s: %s", p.name, e)
    return out


def iter_simulations(base_path: Optional[Path] = None) -> Iterator[Simulation]:
    sim_dir = get_simulations_dir(base_path)
    sim_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(sim_dir.glob("*.json")):
        yield load_simulation_from_file(p)
