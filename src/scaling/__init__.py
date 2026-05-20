"""
Scaling utilities:
  AgentRetirementPolicy  — retire underperforming agents
  CostController         — track LLM token spend
  AgentCreationQueue     — priority queue for dynamic agent creation
  ResourceController     — CPU/memory gate before spawning agents
"""
from __future__ import annotations

import heapq
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


# ── Agent Retirement ──────────────────────────────────────────────────────────

class AgentRetirementPolicy:
    def __init__(self, productivity_threshold: float = 0.05,
                 accuracy_threshold: float = 0.6, min_cycles: int = 10) -> None:
        self.productivity_threshold = productivity_threshold
        self.accuracy_threshold     = accuracy_threshold
        self.min_cycles             = min_cycles

    def should_retire(self, stats: Dict[str, Any]) -> bool:
        cycles = stats.get("total_cycles", 0)
        if cycles < self.min_cycles:
            return False
        cures = stats.get("total_cure_hypotheses", 0)
        if cures / max(cycles, 1) < self.productivity_threshold:
            return True
        if "accuracy" in stats and stats["accuracy"] < self.accuracy_threshold:
            return True
        return False


# ── Cost Controller ───────────────────────────────────────────────────────────

class CostController:
    def __init__(self, token_budget_per_hour: Optional[int] = None,
                 high_cost_threshold_ratio: float = 0.9) -> None:
        self.token_budget_per_hour      = token_budget_per_hour
        self.high_cost_threshold_ratio  = high_cost_threshold_ratio
        self._lock                      = threading.Lock()
        self._tokens_this_hour: int     = 0
        self._hour_start: float         = time.time()

    def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            now = time.time()
            if now - self._hour_start >= 3600:
                self._tokens_this_hour = 0
                self._hour_start = now
            self._tokens_this_hour += prompt_tokens + completion_tokens

    def is_over_budget(self) -> bool:
        if not self.token_budget_per_hour:
            return False
        with self._lock:
            return self._tokens_this_hour >= self.token_budget_per_hour * self.high_cost_threshold_ratio


# ── Priority Queue ────────────────────────────────────────────────────────────

_cost_controller: Optional[CostController] = None
_cost_controller_lock = threading.Lock()


def get_cost_controller() -> CostController:
    """Return one process-wide CostController instance."""
    global _cost_controller
    if _cost_controller is not None:
        return _cost_controller

    with _cost_controller_lock:
        if _cost_controller is None:
            token_budget_raw = os.environ.get("LLM_TOKEN_BUDGET_PER_HOUR", "").strip()
            ratio_raw = os.environ.get("LLM_HIGH_COST_THRESHOLD_RATIO", "0.9").strip()

            token_budget: Optional[int] = None
            if token_budget_raw:
                try:
                    token_budget = int(token_budget_raw)
                except ValueError:
                    logger.warning(
                        "Invalid LLM_TOKEN_BUDGET_PER_HOUR=%r; budget disabled",
                        token_budget_raw,
                    )

            try:
                ratio = float(ratio_raw)
            except ValueError:
                ratio = 0.9
                logger.warning(
                    "Invalid LLM_HIGH_COST_THRESHOLD_RATIO=%r; using 0.9",
                    ratio_raw,
                )

            _cost_controller = CostController(
                token_budget_per_hour=token_budget,
                high_cost_threshold_ratio=ratio,
            )
    return _cost_controller


def reset_cost_controller() -> None:
    """Reset shared controller (primarily for tests)."""
    global _cost_controller
    with _cost_controller_lock:
        _cost_controller = None


@dataclass(order=True)
class PriorityRequest:
    priority: float
    timestamp: float = field(compare=False)
    payload: dict    = field(compare=False)
    callback: Optional[Callable[[dict], None]] = field(compare=False)


class AgentCreationQueue:
    def __init__(self, max_rate: Optional[int] = None) -> None:
        self._heap: list[PriorityRequest] = []
        self._lock = threading.Lock()
        self._max_rate = max_rate
        self._recent: list[float] = []

    def push(self, priority: float, payload: dict,
             callback: Optional[Callable[[dict], None]] = None) -> None:
        with self._lock:
            heapq.heappush(self._heap,
                           PriorityRequest(-priority, time.time(), payload, callback))

    def pop_ready(self) -> Optional[PriorityRequest]:
        with self._lock:
            if not self._heap:
                return None
            if self._max_rate is not None:
                now = time.time()
                self._recent = [t for t in self._recent if now - t < 3600]
                if len(self._recent) >= self._max_rate:
                    return None
            req = heapq.heappop(self._heap)
            if self._max_rate is not None:
                self._recent.append(time.time())
            return req

    def size(self) -> int:
        with self._lock:
            return len(self._heap)


# ── Resource Controller ───────────────────────────────────────────────────────

class ResourceController:
    def __init__(self, cpu_threshold: float = 80.0,
                 memory_threshold: float = 80.0) -> None:
        self.cpu_threshold    = cpu_threshold
        self.memory_threshold = memory_threshold

    def can_create_agent(self) -> bool:
        try:
            import psutil
            if psutil.cpu_percent(interval=0.1) >= self.cpu_threshold:
                return False
            if psutil.virtual_memory().percent >= self.memory_threshold:
                return False
        except ImportError:
            pass   # psutil optional
        return True


__all__ = [
    "AgentRetirementPolicy", "CostController",
    "AgentCreationQueue", "PriorityRequest", "ResourceController",
    "get_cost_controller", "reset_cost_controller",
]
