from __future__ import annotations

import threading
from typing import Optional

from .client import LLMClient, SAFE_DEFAULTS, _safe_default_for_task

_shared_llm: Optional[LLMClient] = None
_lock = threading.Lock()


def get_shared_llm() -> LLMClient:
    """Return one process-wide LLMClient instance shared by all modules."""
    global _shared_llm
    if _shared_llm is not None:
        return _shared_llm

    with _lock:
        if _shared_llm is None:
            from ..settings import get_settings

            s = get_settings()
            _shared_llm = LLMClient(
                api_key=s.groq.api_key,
                model=s.groq.model,
                timeout_seconds=s.groq.timeout_seconds,
                max_retries=s.groq.max_retries,
                temperature=s.groq.temperature,
                cache_dir=s.groq.cache_dir,
                use_cache=s.groq.use_cache,
                calls_per_minute=s.groq.calls_per_minute,
                max_concurrent=s.groq.max_concurrent_calls,
            )
    return _shared_llm


def reset_shared_llm() -> None:
    """Reset shared instance (primarily for tests)."""
    global _shared_llm
    with _lock:
        _shared_llm = None


__all__ = [
    "LLMClient",
    "_safe_default_for_task",
    "SAFE_DEFAULTS",
    "get_shared_llm",
    "reset_shared_llm",
]
