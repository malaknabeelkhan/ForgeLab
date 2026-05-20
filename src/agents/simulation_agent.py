"""
Simulation Agent — Ultimate Edition.

Runs a full handoff cycle each poll interval:
  verify → improve → look_for_new_data → find_cure_solution → propose_new_ideas

Key improvements vs original:
  - Uses threading.Event for stop signal (no bare time.sleep blocking shutdown)
  - LLM client is a process-level singleton (not recreated per task call)
  - is_alive() for supervisor health checks
  - Reports use full AgentReport dataclass with all fields
  - memory_summary injected into context before each cycle
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..data.schemas import Simulation, AgentReport
from ..memory.agent_memory import AgentMemory
from ..orchestration.messaging import Message, MessageHub, MessageType
from ..workflows.handoff_runner import run_handoff_cycle
from ..utils.metrics import increment_simulation_cycles

logger = logging.getLogger(__name__)


class SimulationAgent:
    """
    One agent per simulation.
    Each cycle runs the full handoff pipeline and publishes an AgentReport.
    """

    def __init__(
        self,
        agent_id: str,
        simulation: Simulation,
        poll_interval: Optional[int] = None,
        memory_path: Optional[Path] = None,
        max_memory_history: int = 100,
    ) -> None:
        self.agent_id   = agent_id
        self.simulation = simulation
        self._hub: Optional[MessageHub] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._memory = AgentMemory(
            agent_id=agent_id,
            persist_path=memory_path,
            max_history=max_memory_history,
        )

        if poll_interval is None:
            try:
                from ..settings import get_settings
                s = get_settings()
                base = s.simulation_agent.poll_interval_seconds
                # Retrospective agents can poll slower — results already known
                self._poll_interval = base * 2 if simulation.results_known else base
            except Exception:
                self._poll_interval = 30
        else:
            self._poll_interval = poll_interval

        try:
            from ..settings import get_settings
            self._use_handoff = get_settings().simulation_agent.use_handoff_workflow
        except Exception:
            self._use_handoff = True

    def set_hub(self, hub: MessageHub) -> None:
        self._hub = hub

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name=f"agent-{self.agent_id}")
        self._thread.start()
        logger.info("[%s] Agent started — %s", self.agent_id,
                    self.simulation.disease_or_focus)

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
            self._thread = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        # Jitter: wait a bit so agents don't all hit the API at the same millisecond
        import random
        time.sleep(random.uniform(1.0, 15.0))
        
        while not self._stop_event.is_set():
            try:
                report = self._run_cycle()
                if self._hub and report:
                    self._hub.publish(Message(
                        type=MessageType.AGENT_REPORT,
                        source_id=self.agent_id,
                        target_id="general",
                        payload=report.to_dict(),
                    ))
            except Exception as e:
                logger.exception("[%s] Unexpected error in cycle: %s", self.agent_id, e)
            # FIX: threading.Event.wait() checks stop flag every tick — no blocked shutdown
            self._stop_event.wait(timeout=self._poll_interval)

    def _run_cycle(self) -> Optional[AgentReport]:
        context: dict = {
            "memory_summary": self._memory.get_context_summary(),
            "new_data_summary": "",
        }

        if self._use_handoff:
            state = run_handoff_cycle(self.simulation, context)
            findings_str = " | ".join(state.step_outputs)
            improvements = state.improvement_suggestions
            new_data     = state.new_data + state.web_search_results
            cure_solutions = state.cure_solutions
            new_ideas    = state.new_ideas
            hypotheses   = state.hypotheses
        else:
            # Legacy: run tasks independently (no handoff state threading)
            findings_parts: list[str] = []
            improvements: list[str] = []
            new_data: list[dict] = []
            cure_solutions: list[str] = []
            new_ideas: list[str] = []
            hypotheses: list[dict] = []
            from ..tasks.simulation_tasks import ALL_TASKS
            for task_fn in ALL_TASKS:
                try:
                    result = task_fn(self.simulation, context)
                    findings_parts.append(result.output)
                    if result.task_name == "improve_current":
                        improvements.extend(result.data.get("suggestions", []))
                    elif result.task_name == "look_for_new_data":
                        new_data.extend(result.data.get("new_data", []))
                        context["new_data_summary"] = " ".join(
                            str(d.get("title", d.get("snippet", "")))[:200]
                            for d in new_data[:5]
                        )
                    elif result.task_name == "find_cure_solution":
                        cure_solutions.extend(result.data.get("solutions", []))
                        hypotheses.extend(result.data.get("hypotheses", []))
                    elif result.task_name == "propose_new_ideas":
                        new_ideas.extend(result.data.get("ideas", []))
                except Exception as e:
                    task_name = getattr(task_fn, "task_name", task_fn.__name__)
                    logger.exception("[%s] Task %s failed: %s", self.agent_id, task_name, e)
                    findings_parts.append(f"Error in {task_name}: {e}")
            findings_str = " | ".join(findings_parts)

        report = AgentReport(
            agent_id=self.agent_id,
            simulation_id=self.simulation.id,
            task="full_cycle",
            findings=findings_str[:8000],
            improvements=improvements,
            new_data_found=new_data,
            cure_solutions=cure_solutions,
            new_ideas=new_ideas,
            timestamp=datetime.utcnow().isoformat(),
            raw={
                "disease": self.simulation.disease_or_focus, # legacy compat
                "disease_or_focus": self.simulation.disease_or_focus,
                "results_known": self.simulation.results_known,
                "hypotheses": hypotheses,
            },
        )
        self._memory.add_report(report.to_dict())
        increment_simulation_cycles()
        return report
