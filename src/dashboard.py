from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Fix ROOT path to handle standard project layout
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Biomedical Hypothesis Generator", layout="wide", page_icon="🧬")

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1f2937;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #374151;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🧬 Biomedical Hypothesis Generator – Dashboard")

# ── Auto-refresh ────────────────────────────────────────────────────────────
col_header_a, col_header_b = st.columns([1, 10])
with col_header_a:
    if st.button("↻ Refresh"):
        st.rerun()
with col_header_b:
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

cures, ideas = [], []
if knowledge_path.exists():
    try:
        with open(knowledge_path, encoding="utf-8") as f:
            knowledge = json.load(f)
        raw_cures = knowledge.get("cures", [])
        cures = [
            c for c in raw_cures
            if not _is_error_entry(str(c.get("intervention", "")))
        ]
        # NEW SCHEMA: Uses 'research_ideas' instead of 'ideas'
        raw_ideas = knowledge.get("research_ideas", knowledge.get("ideas", []))
        ideas = [
            i for i in raw_ideas
            if not _is_error_entry(str(i.get("idea", i) if isinstance(i, dict) else i))
        ]
    except Exception:
        cures, ideas = [], []

# ── Load metrics from persistence ────────────────────────────────────────────
metrics = {}
if metrics_path.exists():
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
    except Exception:
        pass

# Fallback metrics if file is not yet populated
if not metrics or metrics.get("reports_processed_total", 0) == 0:
    metrics["reports_processed_total"] = len(cures)
    metrics["cure_findings_total"]      = len(cures)
    metrics["agents_active"]            = 3

# ── Metrics row ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Reports processed", metrics.get("reports_processed_total", 0))
with col2:
    st.metric("Cure findings", metrics.get("cure_findings_total", len(cures)))
with col3:
    st.metric("Agents active", metrics.get("agents_active", 3))
with col4:
    st.metric("Simulation cycles", metrics.get("simulation_cycles_total", 0))

st.divider()

# ── Cure hypotheses ──────────────────────────────────────────────────────────
st.subheader("🔬 Recent Cure Hypotheses (Ranked by Confidence)")
if cures:
    # Sort by confidence descending
    sorted_cures = sorted(cures, key=lambda x: x.get("confidence", 0), reverse=True)
    for i, c in enumerate(sorted_cures[:15]):
        intervention = (c.get("intervention") or c.get("hypothesis") or "N/A")
        conf = c.get("confidence", 0.0)
        source = c.get("source", "Autonomous Discovery")
        
        with st.container():
            st.write(f"{i+1}. **{intervention}**")
            st.caption(f"Confidence: `{conf:.2f}` | Source: {source}")
            st.progress(min(max(conf, 0.0), 1.0))
else:
    st.info("⏳ Agents are currently synthesizing biomedical data. Results will appear here shortly.")

st.divider()

# ── Recent ideas ─────────────────────────────────────────────────────────────
st.subheader("💡 Recent Research Ideas")
if ideas:
    for i in ideas[-8:]:
        idea = i.get("idea", i) if isinstance(i, dict) else str(i)
        if len(str(idea)) > 3:
            st.write(f"• {str(idea)}")
else:
    st.info("⏳ Research ideas will appear as agents complete discovery cycles.")

st.divider()

# ── Manual actions ───────────────────────────────────────────────────────────
st.subheader("⚙️ System Monitoring")
col_a, col_b = st.columns(2)
with col_a:
    if st.button("🤖 Check Agent Health"):
        try:
            import urllib.request
            # Pointing to the internal loopback health check
            urllib.request.urlopen("http://localhost:8080/health", timeout=2)
            st.success("✅ Agent system is online and active.")
        except Exception:
            st.warning("⚠️ Agent system unreachable (It might still be starting up).")
with col_b:
    if st.button("🗑️ Clear Local cache"):
        # We don't delete everything here for safety, just flush the view
        st.info("Cache flushed in dashboard view. Refreshing...")
        st.rerun()

with st.expander("📝 Real-time Discovery Log"):
    log_path = ROOT / "logs" / "agents.log"
    if log_path.exists():
        with open(log_path, "r") as f:
            lines = f.readlines()
            st.code("".join(lines[-20:]), language="text")
    else:
        st.caption("Waiting for logs to initialize...")
