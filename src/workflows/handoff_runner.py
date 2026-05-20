"""
Handoff runner: verify → improve → research → hypothesise → innovate.
Each step receives the accumulated HandoffState from all previous steps.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from ..data.schemas import Simulation
from .handoff_state import HandoffState

logger = logging.getLogger(__name__)

HANDOFF_PIPELINE = [
    "verify_simulation",
    "improve_current",
    "look_for_new_data",
    "find_cure_solution",
    "propose_new_ideas",
]


def _get_ordered_tasks() -> list:
    """Return tasks in pipeline order from plugin registry, falling back to defaults."""
    try:
        from ..plugins.registry import simulation_task_registry
        all_tasks = simulation_task_registry.all_tasks()
    except Exception:
        all_tasks = []

    if not all_tasks:
        from ..tasks.simulation_tasks import ALL_TASKS
        all_tasks = ALL_TASKS

    name_to_fn = {getattr(fn, "task_name", fn.__name__): fn for fn in all_tasks}
    ordered = [name_to_fn[n] for n in HANDOFF_PIPELINE if n in name_to_fn]
    # Append any extra registered tasks not in the pipeline
    for fn in all_tasks:
        if fn not in ordered:
            ordered.append(fn)
    return ordered


def run_handoff_cycle(
    simulation: Simulation,
    context: dict[str, Any],
    state: Optional[HandoffState] = None,
) -> HandoffState:
    """
    Execute one full pipeline cycle, threading HandoffState through each step.
    Returns final HandoffState with all outputs.
    """
    if state is None:
        state = HandoffState()

    for task_fn in _get_ordered_tasks():
        task_name = getattr(task_fn, "task_name", task_fn.__name__)
        # Inject accumulated state into context so each step sees prior outputs
        context["handoff_state"]          = state.to_context_dict()
        context["previous_step_outputs"]  = state.step_outputs

        try:
            result = task_fn(simulation, context)
            state.step_outputs.append(result.output)

            if result.task_name == "verify_simulation":
                state.verification_issues = result.data.get("issues", [])
                state.verification_valid  = result.data.get("valid", True)
            elif result.task_name == "improve_current":
                state.improvement_suggestions = result.data.get("suggestions", [])
            elif result.task_name == "look_for_new_data":
                state.new_data            = result.data.get("new_data", [])
                state.web_search_results  = result.data.get("web_search_results", [])
                context["new_data_summary"] = " ".join(
                    str(d.get("title", d.get("snippet", d.get("content", ""))))[:200]
                    for d in (state.new_data + state.web_search_results)[:5]
                )
            elif result.task_name == "find_cure_solution":
                state.cure_solutions = result.data.get("solutions", [])
                state.hypotheses = result.data.get("hypotheses", [])
            elif result.task_name == "propose_new_ideas":
                state.new_ideas = result.data.get("ideas", [])

        except Exception as e:
            logger.exception("Handoff step %s failed: %s", task_name, e)
            state.step_outputs.append(f"Error in {task_name}: {e}")

    return state
