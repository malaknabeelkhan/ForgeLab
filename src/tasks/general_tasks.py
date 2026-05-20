"""
General Agent Tasks — Ultimate Edition.

Bug fixes vs original:
  - FIXED: duplicate 'top_progress' key in AGGREGATE_SYSTEM prompt schema string
  - FIXED: absolute import 'from src.utils.llm_json' → relative import
  - FIXED: split("```")[1] JSON parsing replaced with parse_llm_json (regex-based)
  - FIXED: confidence heuristic uses log-scale saturation (not linear over-saturating)
  - FIXED: get_settings() called twice in evaluate_cure_confidence → now once
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

# FIX: relative import — original had 'from src.utils.llm_json' which fails outside root
from ..utils.llm_json import parse_llm_json_safe
from ..llm import get_shared_llm

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    task_name: str
    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)


# ── LLM singleton ─────────────────────────────────────────────────────────────

def _get_llm():
    return get_shared_llm()

def _get_model():
    from ..settings import get_settings
    return get_settings().groq.model

MODEL_FAST = _get_model()
MODEL_SMART = _get_model()


def _report_field(report: dict, key: str, default: Any) -> Any:
    if key in report and report.get(key) is not None:
        return report[key]
    raw = report.get("raw", {})
    if isinstance(raw, dict) and key in raw:
        return raw[key]
    return default


# ── aggregate_reports ─────────────────────────────────────────────────────────

# FIX: original had duplicate "top_progress" key in the JSON schema doc string
_AGGREGATE_SYSTEM = """You are a senior clinical research aggregator specialising in geroscience.
Synthesise multiple agent reports into a rigorous finding aggregate.

First, analyze the input reports for themes and novel findings.
Return ONLY valid JSON with these exact keys:
{"reasoning": "step-by-step synthesis", "summary": string, "top_progress": [string], "new_ideas": [string], "cure_solutions": [string], "recurring_issues": [string], "cure_highlights": [string]}

Aggregator Requirements:
1.  **DEDUP & FILTER:** Do NOT repeat the same intervention multiple times. Filter out generic lifestyle advice.
2.  **SPECIFICITY:** Each 'cure_solution' MUST mention a specific biological target or pharmaceutical intervention with a mechanism.
3.  **NO FLUFF:** Any string containing "I hope to see," "as shown by," or similar filler is unacceptable.
4.  **HIGHLIGHTS:** The 'cure_highlights' should focus on the most NOVEL scientific possibility found in the recent search data.

Keep descriptions scientific and technical. No markdown."""

_TIER1_SYSTEM = """You are a clinical trial batch summariser.

First, identify the core findings in this batch.
Return ONLY valid JSON:
{"reasoning": "batch analysis", "summary": string, "cure_solutions": [string], "new_ideas": [string]}

- reasoning: your logic for the summary and extraction
- summary: 2-3 sentence synthesis of this batch
- cure_solutions: up to 3 therapy hypotheses
- new_ideas: up to 3 research ideas
- no markdown, no extra keys"""


def _llm_complete_json(prompt: str, system: str, max_tokens: int,
                       task_name: str, sim_id: str = "general", model: Optional[str] = None) -> dict:
    llm = _get_llm()
    resp = llm.complete(prompt=prompt, system=system, max_tokens=max_tokens,
                        task_name=task_name, simulation_id=sim_id,
                        disease="aging", expect_json=True, model=model)
    if isinstance(resp, dict):
        return resp
    parsed = parse_llm_json_safe(resp, {})  # FIX: no split("```")
    return parsed if isinstance(parsed, dict) else {}


def aggregate_reports(reports: list[dict]) -> TaskResult:
    _empty = {"summary": "", "top_progress": [], "new_ideas": [],
              "cure_solutions": [], "recurring_issues": [], "cure_highlights": []}
    if not reports:
        return TaskResult("aggregate_reports", True, "No reports.", _empty)

    snippets = [
        f"- findings: {str(_report_field(r, 'findings', ''))[:300]}"
        f" | cures: {(_report_field(r, 'cure_solutions', []) or [])[:2]}"
        f" | ideas: {(_report_field(r, 'new_ideas', []) or [])[:2]}"
        for r in reports[-20:]
    ]
    top_progress: list[str] = []
    new_ideas: list[str] = []
    cure_solutions: list[str] = []
    cure_highlights: list[str] = []
    recurring_issues: list[str] = []
    summary = ""

    try:
        parsed = _llm_complete_json(
            "Aggregate these simulation reports:\n" + "\n".join(snippets),
            _AGGREGATE_SYSTEM, 1024, "aggregate_reports", model=MODEL_SMART)
        top_progress     = parsed.get("top_progress", [])
        new_ideas        = parsed.get("new_ideas", [])
        cure_solutions   = parsed.get("cure_solutions", [])
        cure_highlights  = parsed.get("cure_highlights", [])
        recurring_issues = parsed.get("recurring_issues", [])
        summary          = parsed.get("summary", "")
    except Exception as e:
        logger.warning("aggregate_reports LLM failed: %s", e)
        for r in reports:
            cure_solutions.extend(_report_field(r, "cure_solutions", []) or [])
            new_ideas.extend(_report_field(r, "new_ideas", []) or [])
        cure_solutions = list(dict.fromkeys(cure_solutions))[:5]
        new_ideas      = list(dict.fromkeys(new_ideas))[:5]
        summary        = f"Aggregated {len(reports)} reports (LLM unavailable)"

    return TaskResult("aggregate_reports", True,
                      f"Aggregated {len(reports)} reports; cures={len(cure_solutions)}, ideas={len(new_ideas)}",
                      {"summary": summary, "top_progress": top_progress, "new_ideas": new_ideas,
                       "cure_solutions": cure_solutions, "recurring_issues": recurring_issues,
                       "cure_highlights": cure_highlights})


def aggregate_reports_tiered(reports: list[dict], group_size: int = 10) -> TaskResult:
    if not reports:
        return aggregate_reports(reports)

    tier1_summaries: list[str] = []
    all_cures: list[str] = []
    all_ideas: list[str] = []

    for i in range(0, len(reports), group_size):
        group = reports[i: i + group_size]
        snippets = [
            f"findings: {str(_report_field(r, 'findings', ''))[:200]}"
            f" | cures: {(_report_field(r, 'cure_solutions', []) or [])[:2]}"
            for r in group
        ]
        try:
            parsed = _llm_complete_json(
                f"Summarise this batch of {len(group)} clinical reports:\n" + "\n".join(snippets),
                _TIER1_SYSTEM, 512, f"aggregate_tier1_{i // group_size}", model=MODEL_FAST)
            tier1_summaries.append(parsed.get("summary", ""))
            all_cures.extend(parsed.get("cure_solutions", []))
            all_ideas.extend(parsed.get("new_ideas", []))
        except Exception as e:
            logger.warning("Tier-1 batch %d failed: %s", i // group_size, e)
            for r in group:
                all_cures.extend(_report_field(r, "cure_solutions", []) or [])
                all_ideas.extend(_report_field(r, "new_ideas", []) or [])

    top_progress: list[str] = []
    final_summary = ""
    cure_highlights: list[str] = []
    recurring_issues: list[str] = []

    if tier1_summaries:
        try:
            parsed2 = _llm_complete_json(
                "Synthesise these batch summaries:\n" + "\n".join(tier1_summaries),
                _AGGREGATE_SYSTEM, 1024, "aggregate_reports_tier2", model=MODEL_SMART)
            top_progress      = parsed2.get("top_progress", [])
            all_cures.extend(parsed2.get("cure_solutions", []))
            all_ideas.extend(parsed2.get("new_ideas", []))
            cure_highlights   = parsed2.get("cure_highlights", [])
            recurring_issues  = parsed2.get("recurring_issues", [])
            final_summary     = parsed2.get("summary", "")
        except Exception as e:
            logger.warning("Tier-2 aggregation failed: %s", e)
            final_summary = f"Tiered aggregation of {len(reports)} reports (LLM unavailable)"

    cure_solutions = list(dict.fromkeys(all_cures))[:8]
    new_ideas      = list(dict.fromkeys(all_ideas))[:8]
    return TaskResult("aggregate_reports_tiered", True,
                      f"Tiered: {len(reports)} reports → cures={len(cure_solutions)}, ideas={len(new_ideas)}",
                      {"summary": final_summary, "top_progress": top_progress, "new_ideas": new_ideas,
                       "cure_solutions": cure_solutions, "recurring_issues": recurring_issues,
                       "cure_highlights": cure_highlights})


# ── search_clinical_trial_data ────────────────────────────────────────────────

def search_clinical_trial_data(query: str) -> TaskResult:
    from ..settings import get_settings
    st = get_settings()
    if not st.rag.enabled:
        return TaskResult("search_clinical_trial_data", True, "Discovery skipped (RAG disabled)", {"results": []})

    results: list[dict] = []
    try:
        from ..external_apis import ClinicalTrialsGovClient
        for s in ClinicalTrialsGovClient().search(condition=query, count=10):
            results.append({"source": "ClinicalTrials.gov", **s})
    except Exception as e:
        logger.warning("CT.gov search failed: %s", e)
    try:
        from ..external_apis import PubMedClient
        res = PubMedClient().search(term=query, max_results=5)
        for a in res.articles:
            results.append({"source": "PubMed", **a.model_dump()})
    except Exception as e:
        logger.warning("PubMed search failed: %s", e)
    return TaskResult("search_clinical_trial_data", True,
                      f"Searched '{query}': {len(results)} results",
                      {"results": results, "query": query})


# ── generate_synthetic_data ───────────────────────────────────────────────────

_SYNTHETIC_SYSTEM = """You are a clinical trial data generator.

First, determine appropriate parameters for a realistic trial.
Return ONLY valid JSON:
{"reasoning": "parameter selection logic", "disease_or_focus": string, "phase": integer, "intervention": string,
 "outcome_measures": [string], "enrollment": integer, "results_known": boolean}

- reasoning: logic for the chosen intervention and outcomes
Realistic aging/longevity research parameters. No markdown, no extra keys."""


def generate_synthetic_data(config: dict) -> TaskResult:
    disease = config.get("disease", "aging")
    phase   = config.get("phase", 2)
    n       = config.get("n", 1)
    payloads: list[dict] = []
    try:
        llm = _get_llm()
        resp = llm.complete(
            prompt=f"Generate {n} synthetic clinical trial simulation payload(s) for "
                   f"disease='{disease}', phase={phase}. Focus on longevity/aging interventions.",
            system=_SYNTHETIC_SYSTEM, max_tokens=1500,
            task_name="generate_synthetic_data", simulation_id="general",
            disease=disease, expect_json=True, model=MODEL_FAST)
        parsed = parse_llm_json_safe(resp, None) if isinstance(resp, str) else resp
        if isinstance(parsed, dict):
            payloads = [parsed]
        elif isinstance(parsed, list):
            payloads = parsed
    except Exception as e:
        logger.warning("Synthetic data generation failed: %s", e)
    if not payloads:
        payloads = [{"disease_or_focus": disease, "phase": phase,
                     "intervention": "NAD+ precursor + senolytic combination",
                     "outcome_measures": ["biological_age", "p16INK4a_burden"],
                     "enrollment": 120, "results_known": False}]
    return TaskResult("generate_synthetic_data", True,
                      f"Generated {len(payloads)} synthetic payload(s)", {"payloads": payloads})


# ── decide_new_agents ─────────────────────────────────────────────────────────

_DECIDE_SYSTEM = """You are a clinical AI research director.

First, assess current coverage vs gaps in the research.
Return ONLY valid JSON:
{"reasoning": "gap assessment", "recommend_new": boolean, "reason": string, "description": {"disease_or_focus": string, "phase": integer, "intervention": string}}

- reasoning: detailed logic for whether to spawn a new agent
- recommend_new: true ONLY if a significant research area is missing
- reason: 1 sentence
- description: only when recommend_new=true, else {}
- no markdown, no extra keys"""


def decide_new_agents(reports: list[dict], agent_count: int,
                      max_cap: Optional[int] = None, knowledge: Any = None) -> TaskResult:
    if max_cap is not None and agent_count >= max_cap:
        return TaskResult("decide_new_agents", True,
                          f"At cap ({max_cap}). No new agents.",
                          {"recommend_new": False, "reason": f"At cap ({max_cap})", "description": {}})
    try:
        known_cures: list[str] = []
        if knowledge:
            try:
                known_cures = [c.get("intervention", "") for c in (getattr(knowledge, "cures", []) or [])[:5]
                               if isinstance(c, dict)]
            except Exception:
                pass
        parsed = _llm_complete_json(
            f"We have {agent_count} active aging simulation agents.\n"
            f"Known cure hypotheses: {known_cures}\n"
            f"Reports this cycle: {len(reports)}\n"
            "Should we spawn a new agent for an under-explored area?",
            _DECIDE_SYSTEM, 512, "decide_new_agents", model=MODEL_FAST)
        recommend   = bool(parsed.get("recommend_new", False))
        reason      = str(parsed.get("reason", ""))
        description = parsed.get("description", {}) or {}
    except Exception as e:
        logger.warning("decide_new_agents LLM failed: %s", e)
        recommend, reason, description = False, "LLM unavailable", {}
    return TaskResult("decide_new_agents", True,
                      f"Agents={agent_count}. Recommend new={recommend}. {reason}",
                      {"recommend_new": recommend, "reason": reason, "description": description})


# ── evaluate_cure_confidence ──────────────────────────────────────────────────

def evaluate_cure_confidence(
    cure_solutions: list[str], reports: list[dict],
    retrospective_count: int = 0, use_llm: bool = False,
    fail_open: bool = True, retrieved_context: str = "",
) -> list[tuple[str, float]]:
    if not cure_solutions:
        return []
    if use_llm:
        raw_scores = _evaluate_cure_confidence_llm(cure_solutions, reports, retrieved_context)
        if not raw_scores and fail_open:
            logger.warning("LLM cure confidence failed; falling back to heuristic (fail_open=True)")
            raw_scores = _heuristic_confidence(cure_solutions, reports)
    else:
        raw_scores = _heuristic_confidence(cure_solutions, reports)

    # LEAD DATA VALIDATOR: The 0.40 Hard Cap
    # Ensure unverified claims can NEVER bypass the governor, regardless of where they are scored.
    final_scores = []
    for cure, score in raw_scores:
        has_citation = False
        has_nct = False
        for r in reports:
            for hyp in (r.get("raw") or {}).get("hypotheses", []):
                intervention_str = str(hyp.get("target_pathway", hyp.get("intervention", "")))
                if cure.lower() in intervention_str.lower():
                    pmids = hyp.get("verified_pmids", []) or hyp.get("pubmed_ids", [])
                    nct = hyp.get("nct_ids", [])
                    if pmids and len(pmids) > 0:
                        has_citation = True
                    if nct and len(nct) > 0:
                        has_nct = True
            if has_citation or has_nct:
                break
        
        if not has_citation and not has_nct:
            score = min(score, 0.40)
        elif has_nct:
            score = max(score, 0.85) # Boost trial-backed findings
        
        final_scores.append((cure, score))
        
    return final_scores


def _heuristic_confidence(cure_solutions: list[str], reports: list[dict]) -> list[tuple[str, float]]:
    # FIX: log-scale saturation — original linear formula saturated at 0.95 with only 9 reports
    n = len(reports)
    base, k = 0.45, 0.15
    confidence = round(min(0.95, base + (1.0 - base) * (1.0 - math.exp(-k * n))), 3)
    return [(c, confidence) for c in cure_solutions if c and c.strip()]


_CURE_CONF_SYSTEM = """You are a clinical evidence evaluator.

First, analyze the evidence strength and potential biases.
Return ONLY valid JSON:
{"reasoning": "evidence analysis", "confidence": float, "rationale": string}

- reasoning: step-by-step logic for the confidence score
- confidence: 0.0-1.0 probability this intervention reduces aging biomarkers
- rationale: one concise sentence
- no markdown, no extra keys"""


def _evaluate_cure_confidence_llm(
    cure_solutions: list[str], reports: list[dict], retrieved_context: str = "",
) -> list[tuple[str, float]]:
    if not cure_solutions:
        return []
        
    scored: list[tuple[str, float]] = []
    try:
        llm = _get_llm()
        # Batched evaluation to save tokens and avoid TPM limits
        targets = [c for c in cure_solutions[:10] if c and c.strip()]
        if not targets:
            return []
            
        solutions_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(targets))
        prompt = (
            f"Evaluate the plausibility of these {len(targets)} longevity interventions based on the context.\n"
            f"Context:\n{retrieved_context[:1500]}\n\n"
            f"Supporting Reports: {len(reports)}\n\n"
            f"Interventions to rate:\n{solutions_text}\n\n"
            "Return a JSON object with 'evaluations' as a list of objects, each containing 'confidence' (0.0-1.0) and 'rationale' (string)."
        )
        
        batch_system = (
            "You are a clinical evidence evaluator. Return ONLY valid JSON: "
            '{"evaluations": [{"confidence": float, "rationale": string}, ...]}'
        )
        
        parsed = _llm_complete_json(prompt, batch_system, 1500, "cure_confidence_batch", model=MODEL_FAST)
        evals = parsed.get("evaluations", [])
        
        for i, target in enumerate(targets):
            conf = 0.5
            if i < len(evals):
                conf = float(evals[i].get("confidence", 0.5))
            scored.append((target, round(max(0.0, min(1.0, conf)), 3)))
            
    except Exception as e:
        logger.warning("LLM batched cure confidence failed: %s", e)
        return []
    return scored


def should_emit_cure_finding(
    scored: list[tuple[str, float]], threshold: float = 0.70,
) -> list[tuple[str, float]]:
    return [(c, conf) for c, conf in scored if conf >= threshold]


_GRANT_SYSTEM = """You are a professional NIH grant writer and geroscience expert.
Synthesise the provided research findings into a compelling NIH R01 "Significance" and "Innovation" narrative.

Return ONLY valid JSON:
{"significance": "A 3-4 paragraph technical synthesis of why this disease area is critical and how the identified pathways address major knowledge gaps.",
 "innovation": "A 2-3 paragraph technical explanation of the innovative aspects of the multi-pathway hypothesis and the novel surveillance-based discovery method."}

Keep the language professional, technical (PhD level), and rigorous. No markdown."""

def generate_grant_narrative(disease: str, observations: list[dict], ideas: list[dict]) -> dict:
    """Generate professional NIH-style narratives using the LLM."""
    obs_summary = "\n".join([f"- {o.get('molecule')}: {o.get('observed_mechanism')}" for o in observations[:5]])
    idea_summary = "\n".join([f"- {i.get('idea')}" for i in ideas[:5]])
    
    prompt = (
        f"Generate Significance and Innovation sections for an R01 grant on {disease}.\n\n"
        f"Key observations:\n{obs_summary}\n\n"
        f"Research ideas:\n{idea_summary}\n\n"
        "Draft the sections in a professional, scientific tone."
    )
    
    try:
        return _llm_complete_json(prompt, _GRANT_SYSTEM, 1500, "generate_grant_narrative", model=MODEL_SMART)
    except Exception as e:
        logger.warning("Grant narrative generation failed: %s", e)
        return {"significance": "", "innovation": ""}
