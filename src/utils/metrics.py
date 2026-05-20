"""
Metrics: in-memory counters persisted to data/metrics.json.
Prometheus-compatible when prometheus-client is installed; otherwise uses file-backed counters.
Dashboard reads metrics.json directly.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_metrics: dict[str, Any] = {
    "reports_processed_total": 0,
    "cure_findings_total": 0,
    "llm_calls_total": 0,
    "llm_cache_hits_total": 0,
    "llm_cache_misses_total": 0,
    "llm_prompt_tokens_total": 0,
    "llm_completion_tokens_total": 0,
    "llm_tokens_total": 0,
    "api_calls_total": 0,
    "api_errors_total": 0,
    "agents_active": 0,
    "simulation_cycles_total": 0,
}
_lock = threading.Lock()


def _metrics_file() -> Path:
    base = Path("data")
    base.mkdir(parents=True, exist_ok=True)
    return base / "metrics.json"


def _persist() -> None:
    try:
        p = _metrics_file()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(_metrics), encoding="utf-8")
        tmp.replace(p)
    except Exception as e:
        logger.debug("Could not persist metrics: %s", e)


def _inc(key: str, persist: bool = False) -> None:
    with _lock:
        _metrics[key] = _metrics.get(key, 0) + 1
    if persist:
        _persist()


def increment_reports_processed() -> None: _inc("reports_processed_total", persist=True)
def increment_cure_findings() -> None:     _inc("cure_findings_total",      persist=True)
def increment_llm_calls() -> None:         _inc("llm_calls_total")
def increment_llm_cache_hit() -> None:     _inc("llm_cache_hits_total")
def increment_llm_cache_miss() -> None:    _inc("llm_cache_misses_total")
def increment_api_calls() -> None:         _inc("api_calls_total")
def increment_api_errors() -> None:        _inc("api_errors_total")
def increment_simulation_cycles() -> None: _inc("simulation_cycles_total", persist=True)


def add_llm_token_usage(
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int | None = None,
    persist: bool = False,
) -> None:
    total = int(total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens))
    with _lock:
        _metrics["llm_prompt_tokens_total"] = _metrics.get("llm_prompt_tokens_total", 0) + int(prompt_tokens)
        _metrics["llm_completion_tokens_total"] = _metrics.get("llm_completion_tokens_total", 0) + int(completion_tokens)
        _metrics["llm_tokens_total"] = _metrics.get("llm_tokens_total", 0) + total
    if persist:
        _persist()


def set_agents_active(n: int) -> None:
    with _lock:
        _metrics["agents_active"] = n
    _persist()


def get_metrics() -> dict[str, Any]:
    try:
        p = _metrics_file()
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return dict(_metrics)


def expose_prometheus(port: int = 9090) -> None:
    try:
        from prometheus_client import Counter, Gauge, start_http_server
        rpt = Counter("reports_processed_total", "Reports processed")
        cur = Counter("cure_findings_total", "Cure findings")
        llm = Counter("llm_calls_total", "LLM calls")
        cyc = Counter("simulation_cycles_total", "Simulation cycles")
        agt = Gauge("agents_active", "Active agents")
        start_http_server(port)
        logger.info("Prometheus metrics on :%d", port)
    except ImportError:
        logger.info("prometheus_client not installed — file metrics only")
