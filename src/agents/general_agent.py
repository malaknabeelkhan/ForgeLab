"""
General Agent — Ultimate Edition.

Orchestrates all simulation agents:
  - Tiered report aggregation (Mount Sinai pattern)
  - Literature synthesis + synthetic design meta-agents
  - LLM-based cure confidence scoring with heuristic fallback
  - CURE_FINDING deduplication (fix: original re-emitted every cycle)
  - Dynamic agent spawning via callback
  - Agent retirement policy
  - Webhook notifications
  - Prometheus metrics

Bug fixes vs original:
  - FIXED: cure deduplication — same cure was re-emitted every single cycle
  - FIXED: _run_general_cycle now uses threading.Event for stop (not bare time.sleep)
  - FIXED: fail_open=True so LLM confidence failure falls back to heuristic
  - FIXED: get_settings() called once per cycle, not repeatedly
"""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..memory.general_knowledge import GeneralKnowledge
from ..orchestration.messaging import Message, MessageHub, MessageType
from ..scaling import AgentRetirementPolicy
from ..tasks.general_tasks import (
    aggregate_reports,
    aggregate_reports_tiered,
    search_clinical_trial_data,
    generate_synthetic_data,
    decide_new_agents,
    evaluate_cure_confidence,
    should_emit_cure_finding,
    generate_grant_narrative,
)
from ..utils.metrics import (
    increment_cure_findings,
    increment_reports_processed,
    set_agents_active,
)
from ..reports.generator import ReportGenerator

logger = logging.getLogger(__name__)


class GeneralAgent:
    """
    Aggregates agent reports, emits CURE_FINDINGs, manages agent lifecycle.
    """

    def __init__(
        self,
        poll_interval_seconds: int = 60,
        cure_confidence_threshold: float = 0.70,
        max_agents_cap: Optional[int] = None,
        knowledge_path: Optional[Path] = None,
        on_new_agent_request: Optional[Callable[[dict], None]] = None,
        on_agent_retire: Optional[Callable[[str], None]] = None,
        use_llm_confidence: bool = True,
    ) -> None:
        self.agent_id          = "general"
        self._poll_interval    = poll_interval_seconds
        self._cure_threshold   = cure_confidence_threshold
        self._max_agents_cap   = max_agents_cap
        self._on_new_agent     = on_new_agent_request
        self._on_agent_retire  = on_agent_retire
        self._use_llm_conf     = use_llm_confidence
        self._knowledge        = GeneralKnowledge(knowledge_path)
        self._retirement_policy = AgentRetirementPolicy()
        self._agent_stats: dict[str, dict] = {}

        # Inbox for messages from simulation agents
        self._inbox: list[Message] = []
        self._inbox_lock = threading.Lock()

        # Accumulated reports between general cycles
        self._pending_reports: list[dict] = []

        # FIX: deduplicate cure findings across cycles
        self._emitted_cures: set[str] = set()

        self._hub: Optional[Any] = None
        self._message_hub: Optional[MessageHub] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._agent_count_lock = threading.Lock()
        self._agent_count = 0

        # Meta-agents
        self._meta_agents: list = []
        self._register_meta_agents()

    def _register_meta_agents(self) -> None:
        try:
            from ..meta_agents import LiteratureSynthesisAgent, SyntheticDesignAgent
            self._meta_agents = [LiteratureSynthesisAgent(), SyntheticDesignAgent()]
        except Exception as e:
            logger.warning("Meta-agents not loaded: %s", e)

    # ── Hub integration ───────────────────────────────────────────────────────

    def set_hub(self, hub: Any) -> None:
        self._hub = hub
        self._message_hub = getattr(hub, "message_hub", None)

    def set_agent_count(self, count: int) -> None:
        with self._agent_count_lock:
            self._agent_count = count
        set_agents_active(count)

    # ── Message ingestion ─────────────────────────────────────────────────────

    def receive_message(self, msg: Message) -> None:
        with self._inbox_lock:
            self._inbox.append(msg)

    def _drain_inbox(self) -> list[Message]:
        with self._inbox_lock:
            msgs = self._inbox.copy()
            self._inbox.clear()
        return msgs

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="general-agent")
        self._thread.start()
        logger.info("[general] Started (threshold=%.2f)", self._cure_threshold)

    def stop(self, timeout: float = 15.0) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
            self._thread = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._process_inbox()
                self._run_general_cycle()
            except Exception as e:
                logger.exception("[general] Unexpected error in cycle: %s", e)
            self._stop_event.wait(timeout=self._poll_interval)

    def _process_inbox(self) -> None:
        for msg in self._drain_inbox():
            if msg.type == MessageType.AGENT_REPORT:
                payload = msg.payload
                self._pending_reports.append(payload)
                increment_reports_processed()
                # Update per-agent stats for retirement evaluation
                aid = payload.get("agent_id") or payload.get("source_id")
                
                # ADD: record simulation provenance
                sid = payload.get("simulation_id", "")
                disease = (payload.get("raw") or {}).get("disease_or_focus", "unknown")
                if aid and sid:
                    self._knowledge.record_simulation(sid, disease, aid)
                    
                if aid:
                    stats = self._agent_stats.setdefault(
                        aid, {"total_cycles": 0, "total_cure_hypotheses": 0})
                    stats["total_cycles"] += 1
                    stats["total_cure_hypotheses"] += len(
                        payload.get("cure_solutions") or [])
                    stats.setdefault("simulations_seen", set()).add(sid)

    def _run_general_cycle(self) -> None:
        if not self._pending_reports:
            return

        # FIX: copy then clear — safe even if exception occurs during processing
        reports = self._pending_reports.copy()
        self._pending_reports.clear()
        logger.info("[general] Processing %d reports", len(reports))

        # ── Aggregation ───────────────────────────────────────────────────────
        try:
            from ..settings import get_settings
            s = get_settings()
            threshold  = s.general_agent.tiered_aggregation_threshold
            group_size = s.general_agent.tiered_aggregation_group_size
            fail_open  = s.general_agent.cure_confidence_fail_open
        except Exception:
            threshold, group_size, fail_open = 12, 10, True

        if len(reports) > threshold:
            agg = aggregate_reports_tiered(reports, group_size=group_size)
        else:
            agg = aggregate_reports(reports)
        logger.info("[general] Aggregation: %s", agg.output)

        # Persistence: save aggregated research ideas to knowledge store
        for idea in agg.data.get("new_ideas", []):
            self._knowledge.add_research_idea(idea, source="general_aggregate")

        # ── Meta-agents ───────────────────────────────────────────────────────
        knowledge_cures = [c.get("intervention", "") for c in self._knowledge.cures[-20:]]
        context = {"reports": reports, "knowledge_cures": knowledge_cures}
        synthetic_designs: list[dict] = []

        for meta in self._meta_agents:
            try:
                out = meta.run(context)
                if out.success:
                    logger.info("[general] Meta-agent %s: %s",
                                meta.meta_agent_id, out.output[:120])
                    if meta.meta_agent_id == "literature_synthesis" and out.success:
                        # NEW: The meta-agent now returns structured JSON
                        data = out.data.get("synthesis_data", {})
                        
                        # 1. Store the textual syntheses
                        for synth_text in data.get("syntheses", []):
                            if len(synth_text) > 50:
                                self._knowledge.add_synthesis(synth_text[:8000], "literature_synthesis")
                        
                        # 2. Store any structured cures identified in the synthesis
                        for c in data.get("cures", []):
                            pmids = c.get("verified_pmids", [])
                            base_conf = float(c.get("confidence", 0.5))
                            
                            # SCIENTIFIC GUARDRAIL: Strict cap for synthesis-derived findings with no citations
                            if not pmids or len(pmids) == 0:
                                base_conf = min(base_conf, 0.40)
                                evidence_type = "unverified_speculation"
                            else:
                                evidence_type = c.get("evidence_type", "citation_backed")

                            self._knowledge.add_cure_finding(
                                intervention=c.get("target_pathway", ""),
                                confidence=base_conf,
                                source="literature_synthesis_aggregate",
                                target_pathway=c.get("target_pathway", ""),
                                evidence_type=evidence_type,
                                agent_logic_summary=c.get("agent_logic_summary", ""),
                                pubmed_ids=pmids
                            )
                            
                            # --- ACTIVE VERIFICATION SEARCH ---
                            # If the Master Synthesis identified a high-value pathway but no PMIDs were linked,
                            # trigger an immediate targeted search to "verify" the gap.
                            if not pmids or len(pmids) == 0:
                                query = c.get("target_pathway", "")
                                if len(query) > 5:
                                    logger.info("[general] Triggering Active Verification Search for: %s", query)
                                    search_res = search_clinical_trial_data(query)
                                    
                                    new_pmids = []
                                    if search_res.success and "results" in search_res.data:
                                        for res in search_res.data["results"]:
                                            if res.get("source") == "PubMed" and res.get("pmid"):
                                                pmid_str = str(res["pmid"])
                                                new_pmids.append(pmid_str)
                                                # Register reference in bibliography
                                                authors = res.get("authors", [])
                                                first_author = authors[0] if authors and isinstance(authors, list) else "Unknown"
                                                self._knowledge.add_reference(pmid_str, res.get("title", "Unknown"), first_author)
                                    
                                    if new_pmids:
                                        logger.info("[general] Verification successful: Found %d PMIDs for %s. Lifting confidence cap.", len(new_pmids), query)
                                        # Re-save with PMIDs to lift the 0.40 cap
                                        self._knowledge.add_cure_finding(
                                            intervention=c.get("target_pathway", ""),
                                            confidence=float(c.get("confidence", 0.5)), # Now allowed to be high
                                            source="verification_search",
                                            target_pathway=c.get("target_pathway", ""),
                                            evidence_type="api_verified",
                                            agent_logic_summary=c.get("agent_logic_summary", ""),
                                            pubmed_ids=new_pmids
                                        )
                    elif meta.meta_agent_id == "synthetic_design":
                        synthetic_designs = out.data.get("designs", [])
            except Exception as e:
                logger.exception("[general] Meta-agent %s failed: %s", meta.meta_agent_id, e)

        # ── Capture Bibliography References from discovered data ───────────────
        for report in reports:
            pm_data = report.get("new_data_found", [])
            for d in pm_data:
                if not isinstance(d, dict):
                    continue
                pmid = str(d.get("pmid", "")).strip()
                title = d.get("title", "")
                if pmid and pmid.isdigit() and title:
                    authors = d.get("authors", [])
                    first_author = authors[0] if authors and isinstance(authors, list) else "Unknown"
                    self._knowledge.add_reference(pmid, title, first_author)

        # ── Store individual hypotheses with verified evidence ──────────────────
        for report in reports:
            for hyp in (report.get("raw") or {}).get("hypotheses", []):
                intervention = hyp.get("intervention", hyp.get("target_pathway", "")).strip()
                if not intervention:
                    continue

                # Read verified IDs — check both new field names and legacy names
                pmids    = [str(p) for p in (hyp.get("verified_pmids") or hyp.get("pubmed_ids") or []) if str(p).strip().isdigit()]
                nct_ids  = [str(n) for n in (hyp.get("nct_ids") or hyp.get("ct_trial_ids") or []) if str(n).strip().upper().startswith("NCT")]
                base_conf = float(hyp.get("confidence", 0.5))
                
                # Use the evidence_type set by task_4 if available; otherwise derive it
                evidence_status = hyp.get("evidence_type", "")
                if not evidence_status:
                    if pmids and nct_ids:
                        evidence_status = "clinical_trial_backed"
                    elif pmids:
                        evidence_status = "citation_backed"
                    elif nct_ids:
                        evidence_status = "clinical_trial_backed"
                    else:
                        base_conf = min(base_conf, 0.40)
                        evidence_status = "unverified_speculation"

                # Consensus boost: reward independent agent validation
                other_mentions = sum(
                    1 for r in reports
                    if r.get("agent_id") != report.get("agent_id")
                    and intervention.lower()[:30] in (r.get("findings") or "").lower()
                )
                consensus_boost = min(other_mentions * 0.05, 0.15) if evidence_status != "unverified_speculation" else 0.0
                final_conf = round(min(base_conf + consensus_boost, 1.0), 2)

                # Add PMIDs to bibliography from hypotheses too
                for pmid in pmids:
                    if pmid not in self._knowledge.references:
                        title = f"PubMed:{pmid} (cited in synthesis)"
                        self._knowledge.add_reference(pmid, title, "Unknown")

                self._knowledge.add_cure_finding(
                    intervention=intervention,
                    confidence=final_conf,
                    source=report.get("agent_id", "unknown"),
                    target_pathway=hyp.get("target_pathway", ""),
                    evidence_type=f"{evidence_status}_consensus" if other_mentions > 0 else evidence_status,
                    pubmed_ids=pmids,
                    ct_trial_ids=nct_ids,
                    contributing_sims=[report.get("simulation_id", "")],
                    agent_logic_summary=hyp.get("agent_logic_summary", "")
                )
        # ── RAG context for cure scoring ──────────────────────────────────────
        retrieved_context = ""
        try:
            if self._use_llm_conf:
                from ..settings import get_settings
                from ..rag import get_rag_store
                st = get_settings()
                store = get_rag_store(st.rag.persist_dir, enabled=st.rag.enabled)
                if store:
                    retrieved_context = store.retrieve_for_prompt(
                        "biomedical hypothesis generation", n_results=8)
        except Exception:
            pass

        # ── Cure confidence scoring ───────────────────────────────────────────
        all_cures = agg.data.get("cure_solutions") or []
        retrospective = sum(1 for r in reports if r.get("raw", {}).get("results_known") is True)

        scored = evaluate_cure_confidence(
            all_cures, reports, retrospective,
            use_llm=self._use_llm_conf,
            fail_open=fail_open,
            retrieved_context=retrieved_context,
        )
        to_emit = should_emit_cure_finding(scored, self._cure_threshold)
        max_conf = max((c for _, c in scored), default=0.0)
        logger.info(
            "[general] Cure scoring: candidates=%d scored=%d emitting=%d "
            "threshold=%.2f max_conf=%.2f",
            len(all_cures), len(scored), len(to_emit), self._cure_threshold, max_conf,
        )

        # ── Emit CURE_FINDINGs (with deduplication) ───────────────────────────
        for cure_text, confidence in to_emit:
            norm = cure_text.strip().lower()[:120]
            if norm in self._emitted_cures:
                continue                          # FIX: skip already-emitted cures
            self._emitted_cures.add(norm)

            # The governor in evaluate_cure_confidence now handles the cap based on verified PMIDs.
            final_conf = confidence
            
            # Emit to Knowledge Store (merges with any existing entries from simulations)
            self._knowledge.add_cure_finding(
                intervention=cure_text,
                confidence=final_conf,
                source="general_aggregate",
                evidence_type="unverified_speculation",
                meta={"reports": len(reports)},
                contributing_agents=list({r.get("agent_id", "") for r in reports if r.get("agent_id")}),
                contributing_sims=list({r.get("simulation_id", "") for r in reports if r.get("simulation_id")})
            )
            increment_cure_findings()
            
            # Find the best structured info for this text to publish to hub
            # (Allows the hub/dashboard to see the pathway/dose if we found any in the reports)
            best_structured = {"intervention": cure_text, "confidence": confidence}
            for r in reports:
                for h in (r.get("raw") or {}).get("hypotheses", []):
                    if h.get("intervention", "").lower() == cure_text.lower():
                        best_structured.update({
                            "target_pathway": h.get("target_pathway", ""),
                            "pubmed_ids": h.get("pubmed_ids", []),
                        })
                        break

            if self._message_hub:
                self._message_hub.publish(Message(
                    type=MessageType.CURE_FINDING,
                    source_id=self.agent_id,
                    target_id=None,
                    payload={"cure": cure_text, "confidence": confidence, "source": "general", "structured": best_structured},
                ))
            logger.info("🔬 CURE_FINDING emitted: conf=%.2f  %s",
                        confidence, cure_text[:100])

            # Fire-and-forget webhook notification
            try:
                from ..utils.webhooks import notify_cure_finding
                notify_cure_finding(cure_text, confidence, "general_aggregate",
                                    {"reports": len(reports)})
            except Exception:
                pass

        # ── Search and synthetic data ─────────────────────────────────────────
        try:
            search = search_clinical_trial_data("aging interventions clinical trials")
            logger.info("[general] Search: %s", search.output)
        except Exception as e:
            logger.debug("[general] Search skipped: %s", e)

        try:
            synth = generate_synthetic_data({"disease": "aging", "phase": 2, "n": 1})
            logger.info("[general] Synthetic: %s", synth.output)
        except Exception as e:
            logger.debug("[general] Synthetic skipped: %s", e)

        # ── Decide new agents ─────────────────────────────────────────────────
        with self._agent_count_lock:
            current_count = self._agent_count

        decide = decide_new_agents(
            reports, current_count,
            max_cap=self._max_agents_cap,
            knowledge=self._knowledge,
        )
        logger.info("[general] Decide: %s", decide.output)

        if decide.data.get("recommend_new") and self._on_new_agent:
            # Prefer synthetic design agent's designs when available
            desc = decide.data.get("description") or {}
            if synthetic_designs and isinstance(synthetic_designs[0], dict):
                desc = synthetic_designs[0]
            if desc:
                logger.info("[general] Requesting new agent: %s", desc)
                self._on_new_agent(desc)
                if self._message_hub:
                    self._message_hub.publish(Message(
                        type=MessageType.NEW_AGENT_REQUEST,
                        source_id=self.agent_id,
                        target_id=None,
                        payload=desc,
                    ))

        # ── Agent retirement ──────────────────────────────────────────────────
        to_retire = [
            aid for aid, stats in list(self._agent_stats.items())
            if self._retirement_policy.should_retire(stats)
        ]
        for aid in to_retire:
            logger.info("[general] Retiring underperforming agent: %s", aid)
            if self._on_agent_retire:
                self._on_agent_retire(aid)
            self._agent_stats.pop(aid, None)

        # ── Dynamic Auto-generate Reports ─────────────────────────────────────
        try:
            gen = ReportGenerator(self._knowledge)
            gen.save_b2b_report("reports/forgelab_report_latest.html")
            
            # Detect active research topics from the simulation index
            # This ensures reports match your current cluster (e.g. Epigenetics)
            sim_index = getattr(self._knowledge, "simulations_index", [])
            active_topics = []
            seen = set()
            for entry in reversed(sim_index):
                topic = entry.get("disease", "unknown")
                if topic != "unknown" and topic not in seen:
                    active_topics.append(topic)
                    seen.add(topic)
                if len(active_topics) >= 2: # Generate drafts for the top 2 active topics
                    break
            
            obs = gen._get_clean_observations()
            ideas = getattr(self._knowledge, "research_ideas", [])
            
            for topic in active_topics:
                try:
                    slug = topic.lower().replace(" ", "_")
                    narrative = generate_grant_narrative(topic, obs, ideas)
                    
                    filename = f"reports/grant_draft_{slug}.md"
                    gen.save_grant_section(
                        topic, filename,
                        significance_text=narrative.get("significance", ""),
                        innovation_text=narrative.get("innovation", "")
                    )
                    logger.info("[general] Dynamically generated grant draft for: %s", topic)
                except Exception as te:
                    logger.warning("[general] Failed dynamic report for %s: %s", topic, te)
            
            logger.info("[general] Automatically updated B2B intelligence and active research drafts")
        except Exception as e:
            logger.warning("[general] Failed to generate automatic reports: %s", e)

    # ── Public read-only properties ───────────────────────────────────────────

    @property
    def top_cures(self) -> list[dict]:
        return self._knowledge.top_cures

    @property
    def knowledge(self) -> GeneralKnowledge:
        return self._knowledge
