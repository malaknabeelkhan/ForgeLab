"""Thread-safe message bus between simulation agents and general agent."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable


class MessageType(str, Enum):
    AGENT_REPORT   = "agent_report"
    GENERAL_COMMAND = "general_command"
    NEW_AGENT_REQUEST = "new_agent_request"
    CURE_FINDING   = "cure_finding"
    SIMULATION_UPDATE = "simulation_update"


@dataclass
class Message:
    type: MessageType
    source_id: str
    target_id: str | None   # None = broadcast / to General
    payload: dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class MessageHub:
    """Thread-safe pub/sub hub."""

    def __init__(self) -> None:
        self._inbox: list[Message] = []
        self._lock  = threading.Lock()
        self._subscribers: list[Callable[[Message], None]] = []

    def publish(self, msg: Message) -> None:
        with self._lock:
            self._inbox.append(msg)
        for sub in self._subscribers:
            try:
                sub(msg)
            except Exception:
                pass

    def subscribe(self, callback: Callable[[Message], None]) -> None:
        self._subscribers.append(callback)

    def drain_inbox(self) -> list[Message]:
        with self._lock:
            out = self._inbox.copy()
            self._inbox.clear()
        return out

    def get_pending_count(self) -> int:
        with self._lock:
            return len(self._inbox)
