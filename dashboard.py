from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Unified Root Pathing
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.reports.generator import ReportGenerator
from src.memory.general_knowledge import GeneralKnowledge

st.set_page_config(page_title="ForgeLab — Autonomous Longevity Research", layout="wide", page_icon="🧬")
st.title("🧬 ForgeLab: Autonomous Longevity Research")

# ── Auto-refresh button ─────────────────────────────────────────────────────
if st.button("↻ Refresh"):
    st.rerun()
st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")
st.divider()

# ── Path Correction (Unified Root) ──────────────────────────────────────────
knowledge_path = ROOT / "data" / "general_knowledge.json"
metrics_path   = ROOT / "data" / "metrics.json"

def _is_error_entry(text: str) -> bool:
    bad = [
        "LLM unavailable", "Notebook cell error", "NameError", "TypeError",
        "AttributeError", "is not defined", "[MOCK]",
        "Mock cure", "Mock hypothesis", "no LLM",
    ]
    return any(b.lower() in text.lower() for b in bad)

observations, verified_obs, ideas = [], [], []
if knowledge_path.exists():
    try:
        with open(knowledge_path, encoding="utf-8") as f:
            knowledge = json.load(f)
        
        # New format: pathway_observations
        raw_obs = knowledge.get("pathway_observations", knowledge.get("cures", []))
        observations = [
            o for o in raw_obs
            if not _is_error_entry(str(o.get("target_pathway", o.get("intervention", ""))))
        ]
        # High-confidence observations for the main metrics and list
        # Now uses the dynamic slider value from the sidebar
        verified_obs = [o for o in observations if o.get("confidence", 0.0) >= conf_threshold]
        
        raw_ideas = knowledge.get("research_ideas", knowledge.get("ideas", []))
        ideas = [
            i for i in raw_ideas
            if not _is_error_entry(str(i.get("idea", i) if isinstance(i, dict) else i))
        ]
    except Exception:
        observations, verified_obs, ideas = [], [], []

# ── Metrics Row ──────────────────────────────────────────────────────────────
metrics = {}
if metrics_path.exists():
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
    except Exception:
        pass

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Reports processed", metrics.get("reports_processed_total", 0))
with col2:
    st.metric("Pathway discoveries", metrics.get("pathway_discoveries_total", len(verified_obs)))
with col3:
    st.metric("Agents active", metrics.get("agents_active", 0))
with col4:
    st.metric("Intelligence nodes", metrics.get("simulation_cycles_total", 0))

st.divider()

# ── Export Deliverables (Manual Batching) ────────────────────────────────────
with st.sidebar:
    st.header("📥 Export Intelligence")
    
    # NEW: Dynamic Confidence Filter Slider
    conf_threshold = st.slider(
        "Evidence Confidence Floor",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="Higher values (0.80+) show only clinical-grade evidence. Lower values (0.40+) show exploratory research."
    )
    st.divider()
    
    st.write("Generate finalized client reports once the data has sufficiently matured.")
    
    if st.button("Generate Reports (Draft in Memory)"):
        with st.spinner("Compiling Professional Reports..."):
            try:
                gk = GeneralKnowledge(knowledge_path)
                gen = ReportGenerator(gk)
                b2b_html = gen.b2b_report(client_name="Proprietary Client", min_confidence=conf_threshold)
                grant_md = gen.grant_section(disease="Aging and Cellular Senescence", min_confidence=conf_threshold)
                
                st.download_button(
                    label="Download B2B Report (HTML)",
                    data=b2b_html,
                    file_name="forgelab_b2b_intelligence.html",
                    mime="text/html",
                    use_container_width=True
                )
                
                st.download_button(
                    label="Download Grant Draft (Markdown)",
                    data=grant_md,
                    file_name="forgelab_grant_draft.md",
                    mime="text/markdown",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Generation failed: {e}")

st.divider()

# ── Discoveries List (All Time) ──────────────────────────────────────────────
st.subheader("🔬 Verified Pathway Observations (All Time)")
if verified_obs:
    # Sort by confirmation count
    sorted_obs = sorted(verified_obs, key=lambda x: x.get("confirmation_count", 1), reverse=True)
    for i, o in enumerate(sorted_obs[:10]):
        pathway = o.get("target_pathway") or o.get("intervention") or "Unknown"
        freq = o.get("literature_frequency", "Low")
        confirmations = o.get("confirmation_count", 1)
        synergies = o.get("observed_synergies", [])
        
        with st.container():
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"**{pathway}**")
                if synergies:
                    st.caption(f"Synergies: {', '.join(synergies)}")
            with col_b:
                st.markdown(f"Freq: `{freq}`")
            
            # Use confirmation count as a visual bar (capped at 10 for display)
            st.progress(min(1.0, confirmations / 10.0))
    
    if len(sorted_obs) > 10:
        with st.expander("See more historical observations..."):
            for o in sorted_obs[10:]:
                st.write(f"• {o.get('target_pathway', o.get('intervention'))}")

st.divider()

# ── LIVE SESSION FEED ────────────────────────────────────────────────────────
st.subheader("🛰️ Live B2B Intelligence Feed (Current Session Only)")
session_obs = [o for o in observations if (time.time() - o.get("first_seen_ts", 0)) < 3600] # Last 60 mins

if session_obs:
    for o in reversed(session_obs[-5:]):
        pathway = o.get("target_pathway") or o.get("intervention") or "Unknown"
        st.success(f"**NEW OBSERVATION:** {pathway}")
        st.caption(f"Logic Summary: {o.get('agent_logic_summary', 'Analyzed via B2B pipeline')}")
else:
    st.info("Waiting for next autonomous discovery cycle (approx. 2-3 mins)...")

st.divider()

# ── Recent ideas ─────────────────────────────────────────────────────────────
st.subheader("💡 Recent Research Ideas")
if ideas:
    for i in ideas[-5:]:
        idea = i.get("idea", i) if isinstance(i, dict) else str(i)
        if len(str(idea)) > 3:
            st.write(f"• {str(idea)}")
else:
    st.info("⏳ Ideas will appear as simulation cycles complete.")
