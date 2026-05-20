"""
Main Entry Point — Ultimate Edition.

Builds the full agent system:
  - N SimulationAgents (handoff pipeline, memory, external APIs)
  - 1 GeneralAgent (aggregation, meta-agents, cure findings, retirement)
  - OrchestrationHub (typed message bus)
  - Supervisor thread (detects dead agents, restarts from persisted memory)
  - Dynamic agent creation (priority queue + resource gate)
  - Health check server (GET /health, GET /ready)
  - Prometheus metrics (optional)
  - Graceful shutdown

Run:
  python -m src.main
  python -m src.main --agents 5 --interval 20
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.settings import get_settings, reset_settings
from src.agents.simulation_agent import SimulationAgent
from src.agents.general_agent import GeneralAgent
from src.data.schemas import Simulation, SimulationType
from src.data.loader import load_all_simulations
from src.orchestration import OrchestrationHub
from src.scaling import AgentCreationQueue, ResourceController
from src.plugins.agent_loader import load_agent_class, load_agent_factory
from src.utils.logging_utils import setup_logging
from src.utils.metrics import set_agents_active, expose_prometheus

logger = logging.getLogger(__name__)

_shutdown_event = threading.Event()

# ── Default simulation bank (10 aging hallmarks) ──────────────────────────────

DEFAULT_SIMULATIONS = [
    # ── PRIMARY: Epigenetic Reprogramming Cluster ─────────────────────────────
    {"id": "sim_011", "disease_or_focus": "Epigenetic Reprogramming",
     "phase": 1, "intervention": "OSKM factor induction",
     "outcome_measures": ["epigenetic age reversal", "cell identity maintenance"],
     "enrollment": 40, "results_known": False},
    
    {"id": "sim_012", "disease_or_focus": "Partial Cellular Reprogramming",
     "phase": 1, "intervention": "Transient OSKM expression via mRNA",
     "outcome_measures": ["senescence markers", "metabolic restoration"],
     "enrollment": 30, "results_known": False},
     
    {"id": "sim_013", "disease_or_focus": "DNA Methylation Aging Clock",
     "phase": 2, "intervention": "Metabolic-Epigenetic diet (Hyman/Fitzgerald)",
     "outcome_measures": ["Horvath Clock", "GrimAge", "DunedinPACE"],
     "enrollment": 150, "results_known": False},
     
    {"id": "sim_014", "disease_or_focus": "Histone Acetylation Longevity",
     "phase": 1, "intervention": "HDAC inhibitors (Vorinostat/Butyrate)",
     "outcome_measures": ["H3K9ac levels", "stress resistance", "lifespan"],
     "enrollment": 50, "results_known": False},
     
    {"id": "sim_015", "disease_or_focus": "Yamanaka Factors Rejuvenation",
     "phase": 1, "intervention": "Oct4/Sox2/Klf4/c-Myc viral delivery",
     "outcome_measures": ["tissue regeneration", "organ function recovery"],
     "enrollment": 25, "results_known": False},

    # ── Supporting Hallmarks ──────────────────────────────────────────────────
    {"id": "sim_001", "disease_or_focus": "Cellular Senescence",
     "phase": 2, "intervention": "Dasatinib + Quercetin (D+Q)",
     "outcome_measures": ["p16INK4a", "SASP factors", "physical function"],
     "enrollment": 120, "results_known": False},
    {"id": "sim_002", "disease_or_focus": "Mitochondrial Dysfunction",
     "phase": 2, "intervention": "Urolithin A / NAD+ precursors",
     "outcome_measures": ["mitophagy flux", "VO2 max", "ATP production"],
     "enrollment": 150, "results_known": False},
]


def _make_sim(d: dict) -> Simulation:
    return Simulation(
        id=d["id"],
        type=SimulationType.RETROSPECTIVE if d.get("results_known") else SimulationType.BLINDED,
        disease_or_focus=d["disease_or_focus"],
        payload={k: v for k, v in d.items()
                 if k not in ("id", "disease_or_focus", "results_known")},
        metadata={},
        results_known=d.get("results_known", False),
    )


def run(
    agent_count: Optional[int] = None,
    poll_interval: Optional[int] = None,
    config_path: Optional[Path] = None,
) -> None:
    if config_path:
        reset_settings()  # force re-read with custom config path
    s = get_settings(config_path)

    setup_logging(
        level=s.logging.level,
        log_file=s.logging.file,
        json_format=s.logging.json_format,
    )

    google_key = os.environ.get("GOOGLE_API_KEY")
    if not s.groq.api_key and not google_key:
        logger.error(
            "Neither GROQ_API_KEY nor GOOGLE_API_KEY is set! "
            "Please add at least one key to your .env file.")
        sys.exit(1)

    n_agents = agent_count or s.deployment.agent_count
    interval = poll_interval or s.simulation_agent.poll_interval_seconds

    active_model = s.groq.model
    logger.info("=" * 60)
    logger.info("FORGELAB BIO-INTELLIGENCE ENGINE")
    logger.info("-" * 60)
    logger.info(f"Inference Model: {active_model}")
    logger.info(f"Agents Active:   {n_agents} simulation + 1 general")
    logger.info(f"RAG Subsystem:   {'ENABLED' if s.rag.enabled else 'DISABLED'}")
    logger.info(f"LLM Caching:     {'ENABLED' if s.groq.use_cache else 'DISABLED'}")
    logger.info(f"PubMed API:      {'ENABLED' if s.external_apis.pubmed_enabled else 'DISABLED'}")
    logger.info(f"Rate Limiting:   {s.groq.calls_per_minute} RPM (distributed)")
    logger.info("=" * 60)
    
    start_time = time.time()

    # ── Paths ─────────────────────────────────────────────────────────────────
    memory_dir   = Path(s.memory.memory_dir)
    knowledge_path = Path(s.memory.general_knowledge_path)
    memory_dir.mkdir(parents=True, exist_ok=True)
    knowledge_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load simulations (from simulations/ dir, fallback to built-in bank) ──
    disk_sims = load_all_simulations(_root)
    raw_sims = []
    
    if disk_sims:
        raw_sims.extend(disk_sims[:n_agents])
        logger.info("Loaded %d simulations from disk", len(raw_sims))
        
    # Supplement from defaults if we don't have enough to meet n_agents
    if len(raw_sims) < n_agents:
        needed = n_agents - len(raw_sims)
        logger.info("Supplementing with %d built-in simulations to reach target of %d", needed, n_agents)
        for i in range(needed):
            # Offset by disk_sims length to avoid duplicates from default bank if possible
            default_idx = i % len(DEFAULT_SIMULATIONS)
            sim = _make_sim(DEFAULT_SIMULATIONS[default_idx])
            sim.id = f"sim_built_{i + 1:03d}"
            raw_sims.append(sim)
    
    raw_sims = raw_sims[:n_agents] # Safety cap
    logger.info("Workforce initialized: %d simulation agents active", len(raw_sims))

    # ── Plugin: custom agent class / factory ──────────────────────────────────
    agent_dir_path = Path(s.plugins.agent_dir) if s.plugins.agent_dir else None
    CustomClass    = load_agent_class(agent_dir_path)
    custom_factory = load_agent_factory(agent_dir_path)
    if CustomClass:
        logger.info("Using custom agent class: %s", CustomClass.__name__)
    elif custom_factory:
        logger.info("Using custom agent factory")

    # ── Scaling helpers ───────────────────────────────────────────────────────
    resource_ctrl  = ResourceController()
    creation_queue = AgentCreationQueue()
    agents: list[SimulationAgent] = []
    agents_lock = threading.Lock()
    agent_registry: dict[str, tuple[Simulation, Path]] = {}

    # ── Agent factory ─────────────────────────────────────────────────────────
    def make_agent(agent_id: str, sim: Simulation, mem_path: Path) -> SimulationAgent:
        kwargs = dict(
            agent_id=agent_id, simulation=sim,
            poll_interval=interval,
            memory_path=mem_path,
            max_memory_history=s.memory.max_history_per_agent,
        )
        if custom_factory:
            return custom_factory(**kwargs)
        if CustomClass:
            return CustomClass(**kwargs)
        return SimulationAgent(**kwargs)

    # ── General agent ─────────────────────────────────────────────────────────
    general_agent = GeneralAgent(
        poll_interval_seconds=max(interval * 2, 60),
        cure_confidence_threshold=s.general_agent.cure_confidence_threshold,
        max_agents_cap=s.general_agent.max_agents_cap,
        knowledge_path=knowledge_path,
        use_llm_confidence=s.general_agent.cure_confidence_use_llm,
    )

    hub = OrchestrationHub(general_agent)
    general_agent.set_hub(hub)
    hub.link_all_to_general()

    # ── Dynamic agent creation callback ───────────────────────────────────────
    def do_create_agent(payload: dict) -> None:
        with agents_lock:
            current = len(agents)
        cap = s.general_agent.max_agents_cap
        if cap is not None and current >= cap:
            logger.warning("At max agents cap (%s); ignoring creation request", cap)
            return
        if not resource_ctrl.can_create_agent():
            logger.warning("Insufficient resources; skipping agent creation")
            return
        try:
            new_id  = f"agent_dyn_{current:03d}"
            new_sim = Simulation(
                id=f"sim_dyn_{current:03d}",
                type=SimulationType.PROSPECTIVE,
                disease_or_focus=payload.get("disease_or_focus", "aging"),
                payload={
                    "phase":            payload.get("phase", 2),
                    "intervention":     payload.get("intervention", "novel intervention"),
                    "outcome_measures": ["biological_age", "primary_endpoint"],
                    "enrollment":       100,
                },
                metadata={"source": "dynamic", "request": payload},
                results_known=False,
            )
            mem_path = memory_dir / f"{new_id}_memory.json"
            agent    = make_agent(new_id, new_sim, mem_path)
            hub.register_simulation_agent(agent)
            agent.start()
            with agents_lock:
                agents.append(agent)
                agent_registry[new_id] = (new_sim, mem_path)
            general_agent.set_agent_count(len(agents))
            logger.info("Dynamic agent created: %s for %s",
                        new_id, new_sim.disease_or_focus)
        except Exception as e:
            logger.exception("Failed to create dynamic agent: %s", e)

    def on_new_agent_request(payload: dict) -> None:
        creation_queue.push(1.0, payload, callback=do_create_agent)

    def on_agent_retire(agent_id: str) -> None:
        with agents_lock:
            agent = next((a for a in agents if a.agent_id == agent_id), None)
            if not agent:
                return
            agent.stop(timeout=5)
            hub.unregister_simulation_agent(agent_id)
            agents.remove(agent)
            agent_registry.pop(agent_id, None)
        # Archive memory file
        mem_path = memory_dir / f"{agent_id}_memory.json"
        if mem_path.exists():
            archive = memory_dir / "archive"
            archive.mkdir(exist_ok=True)
            try:
                shutil.move(str(mem_path), archive / f"{agent_id}_memory.json")
            except Exception as e:
                logger.warning("Could not archive memory for %s: %s", agent_id, e)
        logger.info("Agent retired: %s", agent_id)

    general_agent._on_new_agent    = on_new_agent_request
    general_agent._on_agent_retire = on_agent_retire

    # ── Start initial agents ──────────────────────────────────────────────────
    for i, sim in enumerate(raw_sims):
        aid      = f"agent_{i:03d}"
        mem_path = memory_dir / f"{aid}_memory.json"
        agent    = make_agent(aid, sim, mem_path)
        hub.register_simulation_agent(agent)
        agents.append(agent)
        agent_registry[aid] = (sim, mem_path)

    # Metric Transparency: Simulation Agents + 1 General Agent
    general_agent.set_agent_count(len(agents) + 1)
    general_agent.start()

    for a in agents:
        a.start()
        time.sleep(0.3)   # stagger starts to avoid rate-limit burst

    # ── Background: drain creation queue ──────────────────────────────────────
    def queue_worker() -> None:
        while not _shutdown_event.is_set():
            req = creation_queue.pop_ready()
            if req is not None and resource_ctrl.can_create_agent():
                if req.callback:
                    req.callback(req.payload)
            _shutdown_event.wait(timeout=5)

    threading.Thread(target=queue_worker, daemon=True, name="queue-worker").start()

    # ── Supervisor: restart dead agents from persisted memory ─────────────────
    def supervisor_loop() -> None:
        interval_s = s.deployment.supervisor_interval_seconds or 30
        while not _shutdown_event.is_set():
            _shutdown_event.wait(timeout=interval_s)
            if _shutdown_event.is_set():
                break
            with agents_lock:
                for i, a in enumerate(agents):
                    if a.is_alive():
                        continue
                    reg = agent_registry.get(a.agent_id)
                    if not reg:
                        continue
                    sim, mem_path = reg
                    try:
                        hub.unregister_simulation_agent(a.agent_id)
                        new_agent = make_agent(a.agent_id, sim, mem_path)
                        hub.register_simulation_agent(new_agent)
                        new_agent.start()
                        agents[i] = new_agent
                        logger.info("Supervisor restarted agent %s", a.agent_id)
                    except Exception as e:
                        logger.exception("Supervisor failed to restart %s: %s", a.agent_id, e)

    threading.Thread(target=supervisor_loop, daemon=True, name="supervisor").start()

    # ── Observability ─────────────────────────────────────────────────────────
    if s.metrics.enabled:
        expose_prometheus(s.metrics.prometheus_port)
    if s.metrics.health_port > 0:
        from src.utils.health_server import start_health_server, set_ready
        start_health_server(s.metrics.health_port)
        set_ready(True)   # Mark ready after agents start

    logger.info("[main] All %d agents running. Press Ctrl+C to stop.", len(agents))

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    def shutdown(signum=None, frame=None) -> None:
        logger.info("[main] Shutdown requested — stopping agents...")
        _shutdown_event.set()
        
        # Signal all agents simultaneously before any sequential joining
        try:
            general_agent._stop_event.set()
        except AttributeError:
            pass
            
        with agents_lock:
            for a in agents:
                try:
                    a._stop_event.set()
                except AttributeError:
                    pass

        # Then join with shorter timeouts
        general_agent.stop(timeout=2)
        with agents_lock:
            for a in agents:
                a.stop(timeout=1)
                
        _print_summary(general_agent)
        logger.info("[main] Shutdown complete.")
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Main thread: wait ─────────────────────────────────────────────────────
    try:
        while not _shutdown_event.is_set():
            time.sleep(30)
            _print_summary(general_agent, start_ts=start_time)
    except KeyboardInterrupt:
        shutdown()


def _print_summary(ga: GeneralAgent, start_ts: float = 0.0) -> None:
    cures = ga.top_cures
    # Filter for session-only findings (discovered after start_ts)
    session_cures = [c for c in cures if c.get("first_seen_ts", 0) >= start_ts]
    
    if not session_cures:
        return
        
    logger.info("=" * 60)
    logger.info(">> NEW SESSION DISCOVERIES (%d total)", len(session_cures))
    for i, c in enumerate(session_cures[:10], 1):
        intervention = c.get("intervention", "Unknown")
        logger.info("  %d. [%.2f] %s", i, c.get("confidence", 0.0), intervention)
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Biomedical Hypothesis Generator — Ultimate Edition")
    parser.add_argument("--agents",   type=int,  default=None)
    parser.add_argument("--interval", type=int,  default=None)
    parser.add_argument("--config",   type=Path, default=None)
    args = parser.parse_args()
    run(agent_count=args.agents, poll_interval=args.interval,
        config_path=args.config)
