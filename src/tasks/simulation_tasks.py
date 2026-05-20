"""
Simulation Agent Tasks — Production Edition.

Pipeline:
  1. verify_simulation    — Schema + LLM payload QA; pre-flight PubMed seeding
  2. improve_current      — LLM improvement suggestions with QA feedback injection
  3. look_for_new_data    — PubMed + ClinicalTrials.gov discovery (independent of RAG flag)
  4. find_cure_solution   — LLM synthesis with REAL evidence context + strict ID validation
  5. propose_new_ideas    — LLM novel direction generation

Engineering principles:
  - PubMed/CT discovery is controlled by external_apis.pubmed_enabled — NOT rag.enabled
  - RAG (ChromaDB) is optional enrichment on top of real API data
  - ID validation checks the actual discovered data from THIS cycle, not an empty set
  - 429 retry-after header is read and respected
  - All evidence is passed downstream in a structured, consistent format
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from ..utils.llm_json import parse_llm_json_safe
from ..data.schemas import B2BResearchIntelligence, LiteratureFrequency, Simulation, validate_payload_against_schema
from ..llm import get_shared_llm

logger = logging.getLogger(__name__)

# ── LLM singleton ─────────────────────────────────────────────────────────────
def _get_llm():
    return get_shared_llm()

def _get_model():
    from ..settings import get_settings
    return get_settings().groq.model

MODEL_FAST = _get_model()
MODEL_SMART = _get_model()

# ── External API helpers ───────────────────────────────────────────────────────
# ENGINEERING NOTE: These helpers check external_apis flags, NOT rag.enabled.
# RAG (ChromaDB) and PubMed are completely separate subsystems.

def _get_pubmed_client():
    from ..settings import get_settings
    s = get_settings()
    if not s.external_apis.pubmed_enabled:
        return None
    from ..external_apis import PubMedClient
    return PubMedClient(api_key_env=s.external_apis.ncbi_api_key_env)


def _get_ct_client():
    from ..settings import get_settings
    s = get_settings()
    if not s.external_apis.clinical_trials_enabled:
        return None
    from ..external_apis import ClinicalTrialsGovClient
    return ClinicalTrialsGovClient()


def _get_eu_ctr_client():
    from ..settings import get_settings
    s = get_settings()
    if not s.external_apis.eu_ctr_enabled:
        return None
    from ..external_apis import EUCTRegisterClient
    return EUCTRegisterClient()


# ── TaskResult ─────────────────────────────────────────────────────────────────
@dataclass
class TaskResult:
    task_name: str
    success: bool
    output: str
    data: dict[str, Any]


# ── System Prompts ─────────────────────────────────────────────────────────────

_VERIFY_SYSTEM = """You are a strict QA reviewer for a clinical simulation.

Analyze the simulation payload. Flag "Sparse Payload" if intervention or endpoints are missing.
Return ONLY valid JSON:
{"reasoning": "step-by-step logic", "valid": boolean, "issues": [string], "quality_score": float}

Rules:
- issues: up to 8 items, each ≤160 chars
- quality_score: 0.0–1.0
- no markdown, no extra keys"""

_IMPROVE_SYSTEM = """You are a clinical trial design expert.

Identify gaps. If payload is sparse, hypothesize a mechanism from known literature for this disease.
Return ONLY valid JSON:
{"reasoning": "design analysis", "suggestions": [string], "priority_improvements": [string]}

Rules:
- suggestions: 3-6 concrete improvements (endpoints, stratification, stats)
- priority_improvements: top 2 most impactful
- each item ≤160 chars, no markdown"""

_CURE_SYSTEM = """You are a computational biomedical synthesizer.

Synthesize the provided PubMed evidence and clinical trial data into a structured research finding.
CONTEXT WINDOW: You will be given real PubMed articles with their PMIDs. You MUST use these.

Return ONLY valid JSON:
{
  "reasoning": "step-by-step evidence synthesis",
  "intervention": "the specific molecule, drug, or compound being studied (required)",
  "molecule_class": "Classification: 'Small Molecule', 'Biological Pathway', 'Mechanism', or 'Peptide' (required)",
  "target_pathway": "specific biological pathway or mechanism (required)",
  "dosage_regimen": "hypothesized concentration/schedule",
  "control_group": "suggested experimental control",
  "observed_synergies": ["molecular interaction string"],
  "literature_frequency": "High|Medium|Low",
  "verified_pmids": ["PMID digits only — ONLY from the provided context"],
  "nct_ids": ["NCTxxxxxxxx — ONLY from the provided context"],
  "agent_logic_summary": "how you connected the evidence (required)"
}

CRITICAL RULES:
1. verified_pmids: ONLY include numeric IDs explicitly shown as [PMID: XXXXXXXX] in the context below.
2. nct_ids: ONLY include IDs shown as [NCT: NCTxxxxxxxx] in the context below.
3. If you see no PMIDs in context, leave verified_pmids as [].
4. target_pathway and agent_logic_summary MUST NOT be empty.
5. Do NOT invent PMIDs. Do NOT include article titles as PMIDs.
6. Focus on MOLECULAR MECHANISMS, not clinical advice."""

_IDEAS_SYSTEM = """You are a clinical trial methodologist identifying novel research directions.

Return ONLY valid JSON:
{"reasoning": "gap analysis", "ideas": [string], "novel_targets": [string], "research_gaps": [string]}

Rules:
- ideas: 4-6 novel research approaches NOT already covered by prior hypotheses
- novel_targets: 2-3 under-explored biological targets
- research_gaps: 2-3 gaps in current research
- each item ≤200 chars, no markdown"""


# ── TASK 1: Verify ─────────────────────────────────────────────────────────────

def task_1_verify_simulation(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    """
    QA step: validates payload schema and triggers pre-flight PubMed seeding
    if the intervention or endpoints are missing.
    
    Pre-flight seeding uses pubmed_enabled (NOT rag.enabled).
    """
    schema_issues = validate_payload_against_schema(simulation.payload)

    # --- PRE-FLIGHT SEEDING: runs whenever PubMed is enabled, regardless of RAG ---
    needs_intervention = not simulation.payload.get("intervention") or \
        str(simulation.payload.get("intervention", "")).lower() in ["unknown", "null", "none", ""]
    needs_endpoints = not simulation.payload.get("outcome_measures") or \
        len(simulation.payload.get("outcome_measures", [])) == 0

    if needs_intervention or needs_endpoints:
        logger.info("[task_1] Sparse payload for '%s'. Running pre-flight PubMed seed.",
                    simulation.disease_or_focus)
        pm = _get_pubmed_client()
        if pm:
            try:
                res = pm.search(
                    term=f"{simulation.disease_or_focus} clinical trial intervention",
                    max_results=3)
                if res and res.articles:
                    for article in res.articles:
                        abs_low = (article.abstract or "").lower()
                        ttl_low = (article.title or "").lower()
                        term_low = simulation.disease_or_focus.lower()
                        
                        if term_low in abs_low or term_low in ttl_low:
                            if needs_intervention:
                                simulation.payload["intervention"] = article.title[:120]
                                simulation.payload["_seeded_pmid"] = article.pmid
                                logger.info("[task_1] Seeded intervention from PMID:%s", article.pmid)
                            if needs_endpoints:
                                simulation.payload["outcome_measures"] = [
                                    "biomarker_response", "safety", "tolerability"]
                                logger.info("[task_1] Seeded default outcome measures.")
                            break
            except Exception as e:
                logger.warning("[task_1] Pre-flight PubMed seed failed: %s", e)
        else:
            # PubMed disabled — apply minimal defaults so simulation can proceed
            if needs_intervention:
                simulation.payload["intervention"] = f"Literature-derived: {simulation.disease_or_focus} pathway modulation"
            if needs_endpoints:
                simulation.payload["outcome_measures"] = ["biomarker_response", "safety"]

    try:
        llm = _get_llm()
        prompt = (
            f"Validate this clinical trial simulation payload:\n"
            f"{json.dumps(simulation.payload, indent=2)}\n"
            f"Disease/focus: {simulation.disease_or_focus}"
        )
        resp = llm.complete(
            prompt=prompt, system=_VERIFY_SYSTEM, max_tokens=512,
            task_name="verify_simulation", simulation_id=simulation.id,
            disease=simulation.disease_or_focus, expect_json=True, model=MODEL_FAST)
        parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else (resp or {})
        llm_issues = parsed.get("issues", [])
        valid = bool(parsed.get("valid", len(llm_issues) == 0))
        quality = float(parsed.get("quality_score", 0.7))
    except Exception as e:
        logger.warning("[task_1] LLM verify failed: %s", e)
        llm_issues, valid, quality = [], len(schema_issues) == 0, 0.5

    all_issues = schema_issues + llm_issues
    return TaskResult(
        task_name="verify_simulation",
        success=valid,
        output=f"QA: {'PASS' if not all_issues else 'ISSUES'} ({len(all_issues)} issues)",
        data={"valid": valid, "issues": all_issues,
              "quality_score": quality, "simulation_id": simulation.id},
    )


task_1_verify_simulation.task_name = "verify_simulation"  # type: ignore


# ── TASK 2: Improve ────────────────────────────────────────────────────────────

def task_2_improve_current(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    """
    Ingests QA feedback from task_1 and proposes concrete improvements.
    If issues were found, they are prepended as a Correction Directive.
    """
    hs = context.get("handoff_state", {})
    verification_issues = hs.get("verification_issues", [])
    memory_summary = context.get("memory_summary", "")

    directive = ""
    if verification_issues:
        directive = f"CORRECTION DIRECTIVE — Address these QA issues first: {verification_issues}\n\n"

    try:
        llm = _get_llm()
        prompt = (
            f"{directive}"
            f"Simulation: {simulation.disease_or_focus}, phase {simulation.payload.get('phase')}\n"
            f"Payload: {json.dumps(simulation.payload)}\n"
            f"Prior context: {memory_summary}\n"
            "Suggest concrete improvements (endpoints, stratification, analyses)."
        )
        resp = llm.complete(
            prompt=prompt, system=_IMPROVE_SYSTEM, max_tokens=512,
            task_name="improve_current", simulation_id=simulation.id,
            disease=simulation.disease_or_focus, expect_json=True, model=MODEL_FAST)
        parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else (resp or {})
        suggestions = parsed.get("suggestions", [])
        priority = parsed.get("priority_improvements", [])
    except Exception as e:
        logger.warning("[task_2] LLM improve failed: %s", e)
        suggestions = ["Add primary endpoint", "Stratify by age", "Include sensitivity analysis"]
        priority = []

    return TaskResult(
        task_name="improve_current", success=True,
        output=f"Generated {len(suggestions)} suggestions.",
        data={"suggestions": suggestions, "priority_improvements": priority,
              "simulation_id": simulation.id},
    )


task_2_improve_current.task_name = "improve_current"  # type: ignore


# ── TASK 3: Look for new data ──────────────────────────────────────────────────

def task_3_look_for_new_data(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    """
    Fetches real external evidence via PubMed and ClinicalTrials.gov.
    
    ENGINEERING NOTE: This runs based on external_apis.pubmed_enabled,
    NOT rag.enabled. The RAG ChromaDB store is a separate optional enrichment.
    Discovered articles are returned as structured dicts with 'pmid' and 'nct_id'
    fields so downstream tasks can build the verified-ID set.
    """
    disease = simulation.disease_or_focus
    # ── Adaptive Re-Anchoring (Anchor Fatigue Prevention) ─────────────────────
    anchors = simulation.payload.get("contextual_anchors")
    empty_cycles = simulation.payload.get("consecutive_empty_cycles", 0)
    broad_topics = {"aging", "longevity", "healthspan", "lifespan", "senescence", "geroscience"}
    
    # TRIGGER: If we've found nothing for 3 cycles, the anchors might be too niche.
    if empty_cycles >= 3:
        logger.info("[task_3] Anchor Fatigue detected (3 empty cycles). Broadening anchors for %s", disease)
        anchors = _generate_contextual_anchors(disease, broaden=True)
        simulation.payload["contextual_anchors"] = anchors
        simulation.payload["consecutive_empty_cycles"] = 0 # Reset
    elif not anchors and disease.lower() not in broad_topics:
        anchors = _generate_contextual_anchors(disease)
        simulation.payload["contextual_anchors"] = anchors
    elif not anchors:
        anchors = list(broad_topics)
    
    new_data: list[dict] = []
    web_results: list[dict] = []

    # ── PubMed ─────────────────────────────────────────────────────────────────
    pm = _get_pubmed_client()
    current_offset = simulation.payload.get("pubmed_offset", 0)
    
    if pm:
        # BROAD QUERY: We search for the focus term alone to cast a wider net
        # and then filter locally to ensure geroscience relevance.
        queries = [
            f"{disease} clinical trial",
            f"{disease} molecular mechanism intervention",
        ]
        for q in queries:
            try:
                res = pm.search(term=q, max_results=5, offset=current_offset)
                matched_articles = []
                if res and hasattr(res, "articles"):
                    for a in res.articles:
                        # Dual-Layer Verification Gate
                        if not passes_anchor_filter(a.abstract or "", a.title or "", disease, anchors):
                            logger.debug("[task_3] Discarding PMID %s: Failed topic/anchor check", a.pmid)
                            continue
                        
                        matched_articles.append(a)
                
                # ── Full-Text Enrichment (Bridge the Gap) ────────────────────
                # For articles that pass the gate, we try to pull 'Results' and 'Conclusions' from PMC
                enriched_articles = pm.enrich_with_full_text(matched_articles)
                
                for a in enriched_articles:
                    new_data.append({
                        "pmid":        a.pmid,
                        "title":       a.title,
                        "abstract":    a.abstract,
                        "full_text":   a.full_text,  # Richer context from PMC (Results/Conclusions)
                        "journal":     a.journal,
                        "pub_date":    a.pub_date,
                        "authors":     a.authors,
                        "source":      "PubMed",
                    })
                
                logger.info("[task_3] PubMed '%s' (offset %d): %d articles (%d passing filter)", 
                            q, current_offset, len(res.articles) if res else 0, len(matched_articles))
            except Exception as e:
                logger.warning("[task_3] PubMed query '%s' failed: %s", q, e)
        
        # Advance the window for the next polling cycle
        simulation.payload["pubmed_offset"] = current_offset + 5
    else:
        logger.info("[task_3] PubMed disabled (PUBMED_ENABLED=False).")

    # ── ClinicalTrials.gov ─────────────────────────────────────────────────────
    ct = _get_ct_client()
    if ct:
        try:
            for s in ct.search(condition=disease, count=5):
                ttl_low = s.get("brief_title", "").lower()
                cond_low = " ".join(s.get("conditions", [])).lower()
                term_low = disease.lower()

                if term_low not in ttl_low and term_low not in cond_low:
                    logger.debug("[task_3] Discarding NCT %s: '%s' not in title/conditions", s.get("nct_id"), disease)
                    continue

                if s.get("nct_id"):
                    new_data.append({
                        "nct_id":      s["nct_id"],
                        "title":       s.get("brief_title", ""),
                        "conditions":  s.get("conditions", []),
                        "source":      "ClinicalTrials.gov",
                    })
            logger.info("[task_3] CT.gov: %d results", len([d for d in new_data if d.get("nct_id")]))
        except Exception as e:
            logger.warning("[task_3] CT.gov search failed: %s", e)

    # ── EU CTR ────────────────────────────────────────────────────────────────
    eu = _get_eu_ctr_client()
    if eu:
        try:
            for t in eu.search(query=disease, count=3):
                ttl_low = t.get("title", "").lower()
                cond_low = " ".join(t.get("conditions", [])).lower()
                term_low = disease.lower()
                
                if term_low not in ttl_low and term_low not in cond_low:
                    logger.debug("[task_3] Discarding EU CTR %s: '%s' not in title/conditions", t.get("nct_id", "Unknown"), disease)
                    continue

                new_data.append({**t, "source": "EU_CT_Register"})
        except Exception as e:
            logger.debug("[task_3] EU CTR failed: %s", e)

    # ── Optional RAG indexing (ChromaDB enrichment, separate from discovery) ──
    try:
        from ..settings import get_settings
        from ..rag import get_rag_store, index_from_new_data
        s = get_settings()
        store = get_rag_store(s.rag.persist_dir, enabled=s.rag.enabled)
        if store and new_data:
            index_from_new_data(new_data, web_results, store)
            logger.debug("[task_3] Indexed %d items into RAG store.", len(new_data))
    except Exception as e:
        logger.debug("[task_3] RAG indexing skipped: %s", e)

    pmid_count = sum(1 for d in new_data if d.get("pmid"))
    nct_count = sum(1 for d in new_data if d.get("nct_id"))
    logger.info("[task_3] Discovered: %d PMIDs, %d NCT IDs for '%s'",
                pmid_count, nct_count, disease)

    # ── State Management: Track failures to prevent Anchor Fatigue ────────────
    if not new_data:
        # Use fresh value from payload in case it was reset during re-anchoring
        current_empty = simulation.payload.get("consecutive_empty_cycles", 0)
        simulation.payload["consecutive_empty_cycles"] = current_empty + 1
    else:
        simulation.payload["consecutive_empty_cycles"] = 0

    return TaskResult(
        task_name="look_for_new_data", success=True,
        output=f"Discovered {pmid_count} PubMed + {nct_count} NCT for {disease}",
        data={"new_data": new_data, "web_search_results": web_results,
              "simulation_id": simulation.id},
    )


task_3_look_for_new_data.task_name = "look_for_new_data"  # type: ignore


# ── TASK 4: Find cure solution ─────────────────────────────────────────────────

def task_4_find_cure_solution(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    """
    Core synthesis step. Builds a rich evidence context from Task 3 results,
    injects them into the LLM prompt, then validates returned IDs against
    the ACTUAL discovered set — not an empty set.
    """
    memory_summary = context.get("memory_summary", "")
    hs = context.get("handoff_state", {})
    improvements = hs.get("improvement_suggestions", [])
    qa_issues = hs.get("verification_issues", [])

    # Build the evidence context from Task 3 results
    raw_new_data: list[dict] = hs.get("new_data", [])
    evidence_lines: list[str] = []
    available_pmids: set[str] = set()
    available_nct_ids: set[str] = set()

    _PMID_RE = re.compile(r"^\d{7,9}$")
    _NCT_RE = re.compile(r"^NCT\d{8}$", re.IGNORECASE)

    for item in raw_new_data:
        pmid = str(item.get("pmid", "")).strip()
        nct_id = str(item.get("nct_id", "")).strip().upper()
        title = item.get("title", "")
        abstract = item.get("abstract", "")[:300]
        source = item.get("source", "Unknown")

        if pmid and _PMID_RE.match(pmid):
            available_pmids.add(pmid)
            line = f"[PMID: {pmid}] [{source}] {title}"
            if abstract:
                line += f"\n  Abstract: {abstract}"
            evidence_lines.append(line)
        elif nct_id and _NCT_RE.match(nct_id):
            available_nct_ids.add(nct_id)
            evidence_lines.append(f"[NCT: {nct_id}] [{source}] {title}")

    evidence_block = "\n\n".join(evidence_lines[:12]) if evidence_lines else \
        "No external evidence retrieved this cycle. Hypothesize from known literature."

    # Optional RAG context as additional enrichment
    rag_context = ""
    try:
        from ..settings import get_settings
        from ..rag import get_rag_store
        s = get_settings()
        store = get_rag_store(s.rag.persist_dir, enabled=s.rag.enabled)
        if store:
            rag_context = store.retrieve_for_prompt(
                f"{simulation.disease_or_focus} cure therapy mechanism", n_results=5)
    except Exception:
        pass

    hypotheses: list[dict] = []
    top_hypothesis = ""
    mechanism = ""

    try:
        llm = _get_llm()
        prompt = (
            f"Disease/Focus: {simulation.disease_or_focus}\n"
            f"Simulation phase: {simulation.payload.get('phase')}\n"
            f"Intervention under study: {simulation.payload.get('intervention', 'unknown')}\n\n"
            f"=== REAL EVIDENCE FROM THIS CYCLE (use PMIDs from here) ===\n"
            f"{evidence_block}\n\n"
            f"=== RAG ENRICHMENT (optional context) ===\n"
            f"{rag_context[:1000] if rag_context else 'None'}\n\n"
            f"=== QA FEEDBACK TO ADDRESS ===\n"
            f"{qa_issues if qa_issues else 'None'}\n\n"
            f"=== IMPROVEMENT SUGGESTIONS ===\n"
            f"{improvements[:3] if improvements else 'None'}\n\n"
            f"=== PRIOR AGENT MEMORY ===\n"
            f"{memory_summary[:400] if memory_summary else 'None'}\n\n"
            "Synthesize the evidence above into a structured finding. "
            "Only cite PMIDs/NCT IDs that appear in the REAL EVIDENCE section above."
        )
        resp = llm.complete(
            prompt=prompt, system=_CURE_SYSTEM, max_tokens=1024,
            task_name="find_cure_solution", simulation_id=simulation.id,
            disease=simulation.disease_or_focus, expect_json=True, model=MODEL_SMART)
        parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else (resp or {})

        # Parse literature frequency
        freq_str = str(parsed.get("literature_frequency", "Low")).lower()
        if freq_str == "high":
            freq = LiteratureFrequency.HIGH
        elif freq_str == "medium":
            freq = LiteratureFrequency.MEDIUM
        else:
            freq = LiteratureFrequency.LOW

        # --- ID VALIDATION: validate against THIS cycle's discovered set ---
        def _clean_pmid(v: str) -> str:
            s = str(v).strip()
            # Strip common LLM prefixes
            for prefix in ("PMID:", "PMID ", "pmid:", "pmid "):
                if s.startswith(prefix):
                    s = s[len(prefix):].strip()
            return s

        def _clean_nct(v: str) -> str:
            s = str(v).strip().upper()
            for prefix in ("NCT:", "NCT "):
                if s.startswith(prefix):
                    s = s[len(prefix):].strip()
            if not s.startswith("NCT"):
                s = "NCT" + s
            return s

        raw_pmids = parsed.get("verified_pmids", []) or []
        raw_ncts = parsed.get("nct_ids", []) or []

        valid_pmids = [
            p for p in [_clean_pmid(x) for x in raw_pmids]
            if _PMID_RE.match(p) and p in available_pmids
        ]
        valid_nct = [
            n for n in [_clean_nct(x) for x in raw_ncts]
            if _NCT_RE.match(n) and n in available_nct_ids
        ]

        # Evidence-based confidence scoring
        is_clinical = any(
            "Clinical Trial" in str(d.get("source", "")) or d.get("nct_id")
            for d in raw_new_data
        )
        if valid_pmids and is_clinical:
            confidence = 0.85
            evidence_type = "clinical_trial_backed"
        elif valid_pmids:
            confidence = 0.75
            evidence_type = "citation_backed"
        elif valid_nct:
            confidence = 0.70
            evidence_type = "clinical_trial_backed"
        else:
            confidence = 0.35
            evidence_type = "unverified_speculation"

        pathway = parsed.get("target_pathway", "").strip() or \
            f"{simulation.disease_or_focus} pathway (synthesized)"
        if not valid_pmids and not valid_nct:
            pathway = f"[Novel Hypothesis] {pathway}"

        b2b = B2BResearchIntelligence(
            intervention=parsed.get("intervention", "").strip() or f"{simulation.disease_or_focus} candidate",
            molecule_class=parsed.get("molecule_class", "Bioactive Compound").strip(),
            target_pathway=pathway,
            dosage_regimen=parsed.get("dosage_regimen", "Not specified"),
            control_group=parsed.get("control_group", "Standard of care"),
            observed_synergies=parsed.get("observed_synergies", []) or [],
            literature_frequency=freq,
            verified_pmids=valid_pmids,
            nct_ids=valid_nct,
            agent_logic_summary=parsed.get("agent_logic_summary", "").strip() or
                f"In-silico synthesis for {simulation.disease_or_focus}.",
            contributing_agents=[context.get("agent_id", "")] if context.get("agent_id") else [],
            contributing_sims=[simulation.id],
        )
        hypotheses = [b2b.model_dump()]
        top_hypothesis = b2b.target_pathway
        mechanism = b2b.agent_logic_summary

        logger.info("[task_4] Synthesis done — PMIDs=%s NCTs=%s conf=%.2f",
                    valid_pmids, valid_nct, confidence)

    except Exception as e:
        logger.warning("[task_4] LLM synthesis failed: %s", e)
        b2b = B2BResearchIntelligence(
            intervention=f"Unknown candidate",
            target_pathway=f"{simulation.disease_or_focus} — synthesis error fallback",
            contributing_sims=[simulation.id],
        )
        hypotheses = [b2b.model_dump()]
        top_hypothesis = b2b.target_pathway
        mechanism = "LLM error — fallback"
        confidence = 0.0
        evidence_type = "unverified_speculation"

    solutions_strs = [h.get("target_pathway", "") for h in hypotheses]

    return TaskResult(
        task_name="find_cure_solution", success=True,
        output=f"Synthesized {len(hypotheses)} finding(s); conf={confidence:.2f}; "
               f"PMIDs={[h.get('verified_pmids') for h in hypotheses]}",
        data={
            "solutions": solutions_strs,
            "hypotheses": hypotheses,
            "top_hypothesis": top_hypothesis,
            "mechanism": mechanism,
            "confidence": confidence,
            "evidence_type": evidence_type,
            "simulation_id": simulation.id,
        },
    )


task_4_find_cure_solution.task_name = "find_cure_solution"  # type: ignore


# ── TASK 5: Propose new ideas ──────────────────────────────────────────────────

def task_5_propose_new_ideas(simulation: Simulation, context: dict[str, Any]) -> TaskResult:
    """Generates novel research directions not already covered by Task 4."""
    memory_summary = context.get("memory_summary", "")
    hs = context.get("handoff_state", {})
    prior_cures = hs.get("cure_solutions", [])

    try:
        llm = _get_llm()
        prompt = (
            f"Disease: {simulation.disease_or_focus}\n"
            f"Phase: {simulation.payload.get('phase')}\n"
            f"Prior hypotheses this cycle: {prior_cures[:3]}\n"
            f"Prior context: {memory_summary[:300]}\n"
            "Propose novel research directions NOT already covered above."
        )
        resp = llm.complete(
            prompt=prompt, system=_IDEAS_SYSTEM, max_tokens=768,
            temperature=0.7,
            task_name="propose_new_ideas", simulation_id=simulation.id,
            disease=simulation.disease_or_focus, expect_json=True, model=MODEL_FAST)
        parsed = parse_llm_json_safe(resp, {}) if isinstance(resp, str) else (resp or {})
        ideas = parsed.get("ideas", [])
        targets = parsed.get("novel_targets", [])
        gaps = parsed.get("research_gaps", [])
    except Exception as e:
        logger.warning("[task_5] LLM ideas failed: %s", e)
        ideas = ["Combination pathway modulation", "Biomarker-stratified subpopulation study"]
        targets, gaps = [], []

    return TaskResult(
        task_name="propose_new_ideas", success=True,
        output=f"Generated {len(ideas)} ideas, {len(targets)} novel targets.",
        data={"ideas": ideas, "novel_targets": targets,
              "research_gaps": gaps, "simulation_id": simulation.id},
    )


task_5_propose_new_ideas.task_name = "propose_new_ideas"  # type: ignore


# ── Contextual Anchor Helper ──────────────────────────────────────────────────

def _generate_contextual_anchors(topic: str, broaden: bool = False) -> list[str]:
    """
    Uses LLM to generate 10 geroscience-specific anchor terms for a given pathway/focus.
    If broaden=True, it relaxes the specificity to avoid "Anchor Fatigue".
    """
    from ..llm import get_shared_llm
    from ..utils.llm_json import parse_llm_json_safe
    
    context_desc = "specifically relevant" if not broaden else "broadly related"
    prompt = f"""
    You are a geroscience search expert. 
    Generate exactly 10 short anchor terms (1-3 words) that indicate a paper about "{topic}" 
    is {context_desc} to aging, longevity, healthspan, or geroscience.
    
    Include a mix of:
    - Broad domain terms (e.g., "aging", "lifespan")
    - Pathway-specific geroscience terms (e.g., "rejuvenation", "epigenetic clock")
    
    {"If the topic is highly specific, include more general geroscience terms to ensure we find related evidence." if broaden else ""}
    
    Return ONLY a JSON list of lowercase strings.
    """
    
    fallback = ["aging", "longevity", "lifespan", "healthspan", "geroscience", "senescence", "age-related", "rejuvenation", "geroprotective", "biomarker of aging"]
    
    try:
        llm = get_shared_llm()
        resp = llm.complete(prompt=prompt, system="Return JSON only", max_tokens=150)
        anchors = parse_llm_json_safe(resp, fallback)
        if isinstance(anchors, list) and len(anchors) > 0:
            return [str(a).lower().strip() for a in anchors][:10]
    except Exception as e:
        logger.warning("Failed to generate contextual anchors for %s: %s", topic, e)
    
    return fallback


def passes_anchor_filter(abstract: str, title: str, 
                         topic: str, anchors: list) -> bool:
    """
    Structured verification gate:
    1. Primary check: full topic phrase must appear.
    2. Secondary check: any one aging anchor must appear.
    """
    text = (abstract + " " + title).lower()
    topic_lower = topic.lower()
    # Primary check: topic concepts must appear
    if topic_lower not in text:
        # Fallback for complex topics (e.g., "A and B")
        sub_topics = [t.strip() for t in topic_lower.replace(" and ", ",").split(",") if t.strip()]
        if not all(sub in text for sub in sub_topics):
            return False
    
    # Secondary check: any one aging anchor must appear
    return any(anchor.lower() in text for anchor in anchors)


# ── Internal Task Registry ──────────────────────────────────────────────────────────────

ALL_TASKS = [
    task_1_verify_simulation,
    task_2_improve_current,
    task_3_look_for_new_data,
    task_4_find_cure_solution,
    task_5_propose_new_ideas,
]


def _register_default_tasks() -> None:
    try:
        from ..plugins.registry import simulation_task_registry
        for fn in ALL_TASKS:
            simulation_task_registry.register(fn, name=fn.task_name)  # type: ignore
    except Exception:
        pass


_register_default_tasks()
