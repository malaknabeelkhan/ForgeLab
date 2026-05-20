"""
General Knowledge Store — Production Edition.

Fixes applied:
  - Zombie placeholder purge on load (deletes legacy 'Hypothesis for X' entries)
  - Jaccard dedup with extended stopwords (oral/weekly/daily/routes)
  - Confidence rounded to 2 decimal places
  - Trend dedup (update in-place, never append duplicate topics)
  - simulations_index dedup (skip if already recorded)
  - dose_details stripped from exported/saved cures (liability field kept internal only)
  - New evidence tiers: citation_backed, unverified_speculation (already in place)
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from .memory_health import load_with_verify, save_with_backup

logger = logging.getLogger(__name__)

_CURE_STOP_WORDS = {
    "therapy","treatment","combination","protocol","using","with","and","or","to","for",
    "the","a","of","in","at","per","day","week","month","inhibition","supplementation",
    "targeting","reduce","promote","enhance","eliminate","senescent","cells","aging",
    "oral","daily","weekly","monthly","twice","once","weeks","days","months","intravenous",
    "infusion","injection","subcutaneous","dose","doses","dosing","administration",
}

_PLACEHOLDER_PATTERNS = [
    r"^hypothesis for\b",
    r"^under-explored\b",
    r"^new senolytic\b",
    r"^comprehensive exploration\b",
    r"^new \w+ therapy or\b",
]

_EVIDENCE_RANKS = {
    "api_verified": 1,
    "Phase2_RCT": 2,
    "clinical_trial_backed": 3,
    "preclinical": 4,
    "citation_backed": 5,
    "in_silico": 6,
    "unverified_speculation": 7,
}

def _get_evidence_rank(ev: str) -> int:
    ev_str = str(ev or "")
    for key, rank in _EVIDENCE_RANKS.items():
        if key in ev_str:
            return rank
    return 99

def _is_placeholder(text: str) -> bool:
    t = text.strip().lower()
    if len(t) < 15:
        return True
    for pat in _PLACEHOLDER_PATTERNS:
        if re.match(pat, t):
            return True
    return False


def _drug_fingerprint(text: str) -> frozenset[str]:
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml)\b[\w/.-]*", " ", text.lower())
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    words = {t for t in cleaned.split() if len(t) >= 3 and t not in _CURE_STOP_WORDS}
    return frozenset(words)


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _is_semantic_duplicate(a: frozenset, b: frozenset) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    shared = a & b
    min_size = min(len(a), len(b))
    min_shared = 1 if min_size <= 3 else 2
    return len(shared) >= min_shared and _jaccard(a, b) >= 0.50


def _is_valid_idea(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 30:
        return False
    low = t.lower()
    if t.startswith("{") and ("unavailable" in low or "null" in low):
        return False
    return True


def _coerce_cure(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict):
        return None
    iv = str(raw.get("intervention", "")).strip()
    if not iv or _is_placeholder(iv):
        return None
    now = time.time()
    first = float(raw.get("first_seen_ts", raw.get("ts", now)) or now)
    last  = float(raw.get("last_confirmed_ts", raw.get("last_confirmed", first)) or first)
    agents = raw.get("contributing_agents", [])
    if not agents and raw.get("source"):
        agents = [raw["source"]]
    def _sl(v):
        return [str(x) for x in v] if isinstance(v, list) else []
    return {
        "intervention":       iv,
        "target_pathway":     str(raw.get("target_pathway", "") or ""),
        "evidence_type":      str(raw.get("evidence_type", "in_silico") or "in_silico"),
        "confidence":         round(float(raw.get("confidence", 0.0) or 0.0), 2),
        "contributing_agents": _sl(agents),
        "contributing_sims":  _sl(raw.get("contributing_sims", [])),
        "pubmed_ids":         _sl(raw.get("pubmed_ids", [])),
        "ct_trial_ids":       _sl(raw.get("ct_trial_ids", [])),
        "first_seen_ts":      first,
        "last_confirmed_ts":  last,
        "confirmation_count": int(raw.get("confirmation_count", 1) or 1),
    }


class GeneralKnowledge:
    def __init__(self, path: Optional[Path] = None):
        self.path = path
        self.cures: list[dict] = []
        self.research_ideas: list[dict] = []
        self.syntheses: list[dict] = []
        self.simulations_index: list[dict] = []
        self.trends: list[dict] = []
        self.references: dict[str, dict] = {} # PMID -> {title, author}
        if path and path.exists():
            self._load()

    def _load(self) -> None:
        if not self.path:
            return
        data, _ = load_with_verify(self.path)
        if data is None:
            return

        removed = merged = 0
        self.cures = []
        for raw in data.get("cures", []):
            cure = _coerce_cure(raw)
            if cure is None:
                removed += 1
                continue
            key = _drug_fingerprint(cure["intervention"])
            found = -1
            for i, ex in enumerate(self.cures):
                if _is_semantic_duplicate(key, _drug_fingerprint(ex["intervention"])):
                    found = i
                    break
            if found == -1:
                self.cures.append(cure)
            else:
                merged += 1
                ex = self.cures[found]
                if cure["confidence"] > ex["confidence"]:
                    ex["confidence"] = cure["confidence"]
                if len(cure.get("target_pathway", "")) > len(ex.get("target_pathway", "")):
                    ex["target_pathway"] = cure["target_pathway"]
                if _get_evidence_rank(cure.get("evidence_type", "")) < _get_evidence_rank(ex.get("evidence_type", "")):
                    ex["evidence_type"] = cure["evidence_type"]
                for f in ("contributing_agents","contributing_sims","pubmed_ids","ct_trial_ids"):
                    ex[f] = list(dict.fromkeys((ex.get(f) or []) + (cure.get(f) or [])))
                ex["last_confirmed_ts"] = max(ex.get("last_confirmed_ts",0), cure["last_confirmed_ts"])
                ex["confirmation_count"] = ex.get("confirmation_count",1) + cure.get("confirmation_count",1)

        self.research_ideas = []
        self.syntheses = []
        for item in data.get("research_ideas", []):
            if isinstance(item, dict) and item.get("idea"):
                self.research_ideas.append(item)
        for item in data.get("syntheses", []):
            if isinstance(item, dict) and item.get("text"):
                self.syntheses.append(item)
        # migrate legacy ideas
        for item in data.get("ideas", []):
            if isinstance(item, dict):
                t = str(item.get("idea",""))
                if _is_valid_idea(t):
                    if len(t) > 300:
                        self.syntheses.append({"text":t.strip(),"source":item.get("source_agent","legacy"),"ts":item.get("ts",time.time()),"word_count":len(t.split())})
                    else:
                        self.research_ideas.append(item)

        self.simulations_index = data.get("simulations_index", [])
        self.trends = data.get("trends", [])
        self.references = data.get("references", {})

        if removed or merged:
            logger.info("Loaded knowledge: removed_placeholders=%d merged_dupes=%d cures=%d", removed, merged, len(self.cures))
            self._save()

    def _save(self) -> None:
        if not self.path:
            return
        # IMPORTANT: dose_details is NOT saved to disk — internal only, never persisted
        clean_cures = []
        for c in self.cures[-500:]:
            entry = dict(c)
            entry.pop("dose_details", None)   # strip liability field before persistence
            clean_cures.append(entry)
        payload = {
            "cures":             clean_cures,
            "research_ideas":    self.research_ideas[-500:],
            "syntheses":         self.syntheses[-100:],
            "simulations_index": self.simulations_index[-200:],
            "trends":            self.trends[-100:],
            "references":        self.references,
        }
        save_with_backup(self.path, payload)

    # ── Public write methods ─────────────────────────────────────────────────

    def add_cure_finding(self, intervention: str, confidence: float,
                         source: str = "", meta: Optional[dict] = None, *,
                         target_pathway: str = "", evidence_type: str = "in_silico",
                         contributing_agents: Optional[list] = None,
                         contributing_sims: Optional[list] = None,
                         pubmed_ids: Optional[list] = None,
                         ct_trial_ids: Optional[list] = None,
                         agent_logic_summary: str = "") -> None:
        # Field-Agnostic Mapping: Support both B2B and Legacy schema keys
        iv = (target_pathway or intervention or "").strip()
        if not iv or _is_placeholder(iv):
            return
        conf = round(float(confidence), 2)
        agents = list(contributing_agents or ([source] if source else []))
        sims   = list(contributing_sims or [])
        pmids  = list(pubmed_ids or [])
        ctids  = list(ct_trial_ids or [])
        key    = _drug_fingerprint(iv)

        for i, ex in enumerate(self.cures):
            exk = _drug_fingerprint(ex["intervention"])
            if not (ex["intervention"].lower() == iv.lower() or _is_semantic_duplicate(key, exk)):
                continue
            self.cures[i]["confirmation_count"] = ex.get("confirmation_count", 1) + 1
            self.cures[i]["last_confirmed_ts"]  = time.time()
            if conf > ex.get("confidence", 0):
                self.cures[i]["confidence"] = conf
            for f, v in (("target_pathway", target_pathway), ("agent_logic_summary", agent_logic_summary)):
                if v and len(v) > len(ex.get(f, "") or ""):
                    self.cures[i][f] = v
            if evidence_type and _get_evidence_rank(evidence_type) < _get_evidence_rank(ex.get("evidence_type", "")):
                self.cures[i]["evidence_type"] = evidence_type
            for f, new in (("contributing_agents", agents),("contributing_sims", sims),
                           ("pubmed_ids", pmids),("ct_trial_ids", ctids)):
                self.cures[i][f] = list(dict.fromkeys((ex.get(f) or []) + new))
            self._save()
            logger.debug("Merged cure: %.2f %s", conf, iv[:60])
            return

        self.cures.append({
            "intervention":      iv,
            "target_pathway":    target_pathway,
            "evidence_type":     evidence_type,
            "confidence":        conf,
            "contributing_agents": agents,
            "contributing_sims": sims,
            "pubmed_ids":        pmids,
            "ct_trial_ids":      ctids,
            "agent_logic_summary": agent_logic_summary,
            "first_seen_ts":     time.time(),
            "last_confirmed_ts": time.time(),
            "confirmation_count": 1,
        })
        self._save()
        logger.info("New cure: %.2f %s", conf, iv[:60])

    def add_research_idea(self, idea: str, disease: str = "aging", source: str = "aggregate") -> None:
        if not idea or len(idea.strip()) < 10 or len(idea) > 1000:
            return
        iw = {w for w in idea.lower().split() if len(w) > 3}
        for ex in self.research_ideas[-30:]:
            ew = {w for w in str(ex.get("idea","")).lower().split() if len(w) > 3}
            if iw and ew and len(iw & ew) / len(iw | ew) >= 0.60:
                return
        self.research_ideas.append({"idea": idea.strip(), "disease": disease, "source": source, "ts": time.time()})
        self._save()

    def add_synthesis(self, text: str, source: str = "literature_synthesis") -> None:
        if not text or len(text.strip()) < 100:
            return
        if text.strip().startswith("{"):
            return
        self.syntheses.append({"text": text.strip(), "source": source, "ts": time.time(), "word_count": len(text.split())})
        self._save()

    def add_trend(self, topic: str, metric: str, value: float) -> None:
        for i, t in enumerate(self.trends):
            if t.get("topic","").lower() == topic.lower() and t.get("metric") == metric:
                self.trends[i]["value"] = value
                self.trends[i]["ts"]    = time.time()
                self._save()
                return
        self.trends.append({"topic": topic, "metric": metric, "value": value, "ts": time.time()})
        self._save()

    def record_simulation(self, sim_id: str, disease: str, agent_id: str) -> None:
        if disease == "unknown":
            return
        for ex in self.simulations_index:
            if ex.get("sim_id") == sim_id and ex.get("agent_id") == agent_id:
                return
        self.simulations_index.append({"sim_id": sim_id, "disease": disease, "agent_id": agent_id})
        self._save()

    @property
    def top_cures(self) -> list[dict]:
        return sorted(self.cures, key=lambda c: c.get("confidence", 0), reverse=True)[:10]

    def export_clean(self) -> list[dict]:
        """Return client-safe cures: no doses, no placeholders, sorted by evidence quality."""
        order = {"Phase2_RCT":0, "preclinical":1, "citation_backed":2, "in_silico":3, "unverified_speculation":4}
        clean = []
        for c in self.cures:
            if _is_placeholder(c.get("intervention","")):
                continue
            entry = {k: v for k, v in c.items() if k != "dose_details"}
            clean.append(entry)
        clean.sort(key=lambda c: (order.get(c.get("evidence_type",""),5), -c.get("confidence",0), -c.get("confirmation_count",0)))
        return clean
    def add_reference(self, pmid: str, title: str, author: str) -> None:
        if not pmid or not title:
            return
        self.references[str(pmid)] = {
            "title": title,
            "author": author or "Unknown Author",
            "ts": time.time()
        }
        self._save()
