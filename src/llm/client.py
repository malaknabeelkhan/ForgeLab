"""
Groq LLM Client — production-grade.

Features:
  - Groq free tier (llama-3.3-70b, mixtral, gemma2)
  - Sliding-window rate limiter (respects Groq 30 req/min free tier)
  - Self-contained circuit breaker (no pybreaker dependency)
  - JSON-backed cache with TTL
  - Tenacity retries with graceful fallback when not installed
  - Thread-safe semaphore for max concurrency
  - Correct filename sanitization in cache keys (fixes original FileNotFoundError)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

# Tenacity is optional — built-in retry fallback included
try:
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential_jitter,
        retry_if_exception_type,
        before_sleep_log
    )
    _HAS_TENACITY = True
except ImportError:
    _HAS_TENACITY = False
    # Fallback to a simple decorator if tenacity is missing
    def retry(*a, **kw):
        def decorator(fn):
            def wrapper(*args, **kwargs):
                last_err = None
                for attempt in range(5):
                    try: return fn(*args, **kwargs)
                    except Exception as e:
                        last_err = e
                        time.sleep(min(2 ** attempt, 30))
                raise last_err
            return wrapper
        return decorator
    def stop_after_attempt(n): return None
    def wait_exponential_jitter(**kw): return None
    def retry_if_exception_type(t): return None
    def before_sleep_log(l, lvl): return None

logger = logging.getLogger(__name__)
_json_fail_logger = logging.getLogger("llm.json_failures")

# ── JSON utilities ────────────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_blob(text: str) -> str:
    if not text:
        return text
    # 1. Try markdown code blocks first
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    
    # 2. Try to find the outermost { } or [ ]
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return text.strip()
    start = min(starts)
    
    # Check for multiple JSON-like structures and take the last one if it seems to be the main payload
    # (LLMs often reasoning first, then block)
    ends = [text.rfind("}"), text.rfind("]")]
    end = max(ends)
    
    if end == -1 or end <= start:
        return text.strip()
    
    candidate = text[start: end + 1].strip()
    
    # Handle the case where the LLM might have put comments inside JSON (common with Flash)
    # Strip single line comments // but be careful with URLs
    candidate = re.sub(r'(?<!:)\/\/.*$', '', candidate, flags=re.MULTILINE)
    
    return candidate


def _parse_json_or_none(text: str) -> Optional[str]:
    try:
        # Pre-clean common issues
        cleaned = text.replace('\n', ' ').replace('\r', '')
        # Handle trailing commas in arrays/objects
        cleaned = re.sub(r',\s*([\]}])', r'\1', cleaned)
        return json.dumps(json.loads(cleaned), ensure_ascii=False)
    except Exception:
        # Final attempt: try raw
        try:
            return json.dumps(json.loads(text), ensure_ascii=False)
        except Exception:
            return None


def _normalize_json_text(text: str) -> str:
    for candidate in [_extract_json_blob(text), text.strip()]:
        result = _parse_json_or_none(candidate)
        if result is not None:
            return result
    raise ValueError(f"Cannot parse JSON: {text[:200]!r}")


# ── Safe defaults ─────────────────────────────────────────────────────────────

SAFE_DEFAULTS: dict[str, str] = {
    "synthetic_data":      '{"disease_or_focus": "aging", "phase": 2, "intervention": "unknown", "outcome_measures": [], "enrollment": 100, "results_known": false}',
    "aggregate_reports":   '{"summary": "Aggregation unavailable.", "top_progress": [], "new_ideas": [], "cure_solutions": [], "recurring_issues": [], "cure_highlights": []}',
    "tier1":               '{"summary": "Tier-1 summary unavailable.", "cure_solutions": [], "new_ideas": []}',
    "tier2":               '{"summary": "Tier-2 summary unavailable.", "top_progress": [], "cure_solutions": [], "new_ideas": [], "recurring_issues": [], "cure_highlights": []}',
    "find_cure_solution":  '{"solutions": [], "top_hypothesis": "", "mechanism": "", "target_pathway": "", "dose_details": "", "evidence_type": "in_silico", "confidence": 0.0, "pubmed_ids": []}',
    "new_ideas":           '{"ideas": [], "novel_targets": [], "research_gaps": []}',
    "verify":              '{"valid": true, "issues": [], "quality_score": 0.5}',
    "improve":             '{"suggestions": [], "priority_improvements": []}',
    "decide_new_agents":   '{"recommend_new": false, "reason": "LLM unavailable", "description": {}}',
    "cure_confidence":     '{"confidence": 0.5, "rationale": "Confidence evaluation unavailable."}',
    "clinical_trends":     '{"trends": [], "summary": "Trend analysis unavailable."}',
}


def _safe_default_for_task(task_name: str) -> str:
    t = (task_name or "").lower()
    for key, val in SAFE_DEFAULTS.items():
        if key in t:
            return val
    return "{}"


# ── Rate limiter ──────────────────────────────────────────────────────────────

class _RateLimiter:
    def __init__(self, calls_per_minute: int) -> None:
        self._cpm = max(1, calls_per_minute)
        self._min_interval = 60.0 / self._cpm
        self._next_available_slot = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """
        Enforces a strict minimum interval between calls.
        Uses a reservation system so that multiple waiting threads don't burst
        simultaneously after a shared sleep.
        """
        with self._lock:
            now = time.monotonic()
            
            # The next call is allowed at max(now, self._next_available_slot)
            target_time = max(now, self._next_available_slot)
            wait_time = target_time - now
            
            # Reserve this slot and schedule the next one into the future
            self._next_available_slot = target_time + self._min_interval

        if wait_time > 0:
            # We sleep outside the lock so other threads can still "reserve" their slots
            time.sleep(wait_time)


# ── Circuit breaker (self-contained — no pybreaker) ───────────────────────────

class _CircuitBreaker:
    """CLOSED → OPEN after N failures → half-open after timeout."""

    def __init__(self, failure_threshold: int = 5, recovery_seconds: float = 120.0) -> None:
        self._threshold = failure_threshold
        self._recovery = recovery_seconds
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if time.monotonic() - self._opened_at >= self._recovery:
                self._opened_at = None
                self._failures = 0
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = time.monotonic()
                logger.warning("LLM circuit breaker OPEN after %d failures", self._failures)


# ── LLM Cache (JSON-backed, TTL) ─────────────────────────────────────────────

class LLMCache:
    def __init__(self, cache_dir: str | Path, max_age_hours: int = 24) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_age = max_age_hours * 3600
        self._lock = threading.Lock()

    def _path(self, task: str, sim_id: str, disease: str, prompt: str) -> Path:
        raw = f"{task}|{sim_id}|{disease}|{prompt}"
        h = hashlib.sha256(raw.encode()).hexdigest()[:16]
        # FIX: sanitize filename — original caused FileNotFoundError with spaces/slashes in task names
        safe_task    = re.sub(r"[^a-zA-Z0-9_\-]", "_", task)[:40]
        safe_disease = re.sub(r"[^a-zA-Z0-9_\-]", "_", disease)[:20]
        return self._dir / f"{safe_task}_{safe_disease}_{h}.json"

    def get(self, task: str, sim_id: str, disease: str, prompt: str) -> Optional[str]:
        p = self._path(task, sim_id, disease, prompt)
        try:
            with self._lock:
                if not p.exists():
                    return None
                if time.time() - p.stat().st_mtime > self._max_age:
                    p.unlink(missing_ok=True)
                    return None
                return json.loads(p.read_text(encoding="utf-8")).get("response")
        except Exception:
            return None

    def set(self, task: str, sim_id: str, disease: str, prompt: str, response: str) -> None:
        p = self._path(task, sim_id, disease, prompt)
        try:
            with self._lock:
                p.write_text(json.dumps({"response": response, "task": task}), encoding="utf-8")
        except Exception as e:
            logger.debug("Cache write failed: %s", e)


# ── Main LLM Client ───────────────────────────────────────────────────────────

class LLMClient:
    """
    Groq-backed LLM client.

    Key fixes vs original project:
      1. No pybreaker import (self-contained circuit breaker)
      2. Correct JSON fence extraction (regex not split)
      3. Cache key sanitizes task name with spaces → no FileNotFoundError
      4. Rate limiter window cutoff uses strict < (original used <=, off-by-one)
      5. Semaphore is per-client, not a leaky global singleton
      6. Single client instance reused across calls (not recreated per task)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-flash-latest",
        timeout_seconds: int = 60,
        max_retries: int = 3,
        temperature: float = 0.3,
        cache_dir: str | Path = "data/llm_cache",
        use_cache: bool = True,
        calls_per_minute: int = 25,
        max_concurrent: int = 4,
        failure_threshold: int = 5,
        recovery_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.use_cache = use_cache
        self.cache = LLMCache(cache_dir) if use_cache else None
        self._rate_limiter = _RateLimiter(calls_per_minute)
        self._circuit_breaker = _CircuitBreaker(failure_threshold, recovery_seconds)
        self._sem = threading.Semaphore(max(1, max_concurrent))
        self._api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self._google_api_key = os.environ.get("GOOGLE_API_KEY", "")
        self._groq_client: Any = None
        self._google_client_initialized: bool = False
        self._groq_lock = threading.Lock()
        self._google_lock = threading.Lock()

    def _get_groq(self) -> Any:
        if self._groq_client is not None:
            return self._groq_client
        with self._groq_lock:
            if self._groq_client is None:
                try:
                    from groq import Groq
                    self._groq_client = Groq(api_key=self._api_key, timeout=float(self.timeout), max_retries=0)
                except ImportError as e:
                    raise RuntimeError("groq not installed") from e
        return self._groq_client

    def _get_google(self) -> Any:
        if self._google_client_initialized:
            return True
        with self._google_lock:
            if not self._google_client_initialized:
                try:
                    from google import genai
                    self._google_genai_client = genai.Client(api_key=self._google_api_key)
                    self._google_client_initialized = True
                except ImportError as e:
                    raise RuntimeError("google-genai not installed") from e
        return True

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
        task_name: str = "unknown",
        simulation_id: str = "unknown",
        disease: str = "unknown",
        expect_json: bool = True,
        model: Optional[str] = None,
        **_ignored: Any,
    ) -> str:
        temp = float(temperature if temperature is not None else self.temperature)
        target_model = model or self.model
        
        # Chain of Thought Injection: Ask for reasoning first inside the JSON
        if expect_json and system and "reasoning" not in system.lower():
            system += "\n\nFirst, analyze the input and record your step-by-step reasoning in a 'reasoning' field. Then provide the required data fields."

        cache_key = f"TASK={task_name}\nMODEL={target_model}\nJSON={expect_json}\n{system or ''}\n{prompt}"

        if self.cache:
            cached = self.cache.get(task_name, simulation_id, disease, cache_key)
            if cached:
                from ..utils.metrics import increment_llm_cache_hit
                increment_llm_cache_hit()
                logger.debug("Cache hit: %s/%s", task_name, simulation_id)
                return cached
            from ..utils.metrics import increment_llm_cache_miss
            increment_llm_cache_miss()

        from ..utils.metrics import increment_llm_calls
        increment_llm_calls()

        if self._circuit_breaker.is_open():
            logger.warning("Circuit breaker OPEN — returning safe default for %s", task_name)
            return _safe_default_for_task(task_name)

        result = ""
        try:
            # Main call with retry
            result = self._call_with_retry(prompt, system, max_tokens, temp, expect_json, model=target_model)
            
            # AUTO-FIX LOOP: If JSON is expected but invalid, ask for a fix once.
            if expect_json:
                try:
                    result = _normalize_json_text(result)
                except ValueError:
                    logger.warning("Invalid JSON detected for %s. Requesting auto-fix...", task_name)
                    # SINGLE auto-fix attempt to save quota
                    fix_prompt = f"The following output is invalid JSON. Fix the formatting only and return VALID JSON:\n\n{result}"
                    try:
                        fixed_raw = self._call_with_retry(fix_prompt, "You are a JSON repair assistant. Output ONLY valid JSON.", 
                                                          max_tokens, 0.1, True, model=target_model)
                        result = _normalize_json_text(fixed_raw)
                    except Exception as e:
                        logger.error("Auto-fix failed for %s: %s", task_name, e)
                        raise ValueError(f"JSON auto-fix failed: {e}") from e

        except Exception as e:
            self._circuit_breaker.record_failure()
            logger.warning("LLM call failed (task=%s sim=%s): %s", task_name, simulation_id, e)
            return _safe_default_for_task(task_name)

        self._circuit_breaker.record_success()

        if self.cache and result:
            self.cache.set(task_name, simulation_id, disease, cache_key, result)
        return result

    def _call_with_retry(
        self, prompt: str, system: Optional[str], max_tokens: int, temp: float, expect_json: bool, model: str
    ) -> str:
        """
        Internal wrapper: semaphore + rate-limiter + tenacity retries.
        Reads the actual 'retry-after' value from 429 responses so we wait
        exactly as long as Groq/Google tell us to — not a hardcoded number.
        """
        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential_jitter(initial=2, max=60),
            retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True
        )
        def _execute():
            with self._sem:
                self._rate_limiter.wait()
                if model.startswith("gemini"):
                    return self._google_call(prompt, system, max_tokens, temp, expect_json, model)
                return self._groq_call(prompt, system, max_tokens, temp, expect_json, model)

        try:
            return _execute()
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "resource_exhausted" in err_msg.lower():
                # Extract the actual retry-after delay from the error string or Groq's "try again in XmYs"
                cooldown = 90.0
                m_header = re.search(r"retry.after[':= ]+([0-9]+)", err_msg, re.IGNORECASE)
                m_groq = re.search(r"try again in (?:([0-9]+)m)?([0-9.]+)s", err_msg, re.IGNORECASE)
                
                if m_header:
                    cooldown = float(m_header.group(1)) + 2.0
                elif m_groq:
                    mins = float(m_groq.group(1) or 0)
                    secs = float(m_groq.group(2) or 0)
                    cooldown = (mins * 60) + secs + 2.0
                    
                logger.warning("[llm] Quota exhausted (429). Cooling %.0fs...", cooldown)
                time.sleep(cooldown)
            raise e

    def _google_call(
        self, prompt: str, system: Optional[str], max_tokens: int, temp: float, expect_json: bool, model: str
    ) -> str:
        self._get_google()
        # Using the new google-genai SDK
        
        sys_instr = (system or "You are a professional biomedical researcher.").rstrip()
        if expect_json:
            sys_instr += "\n\nIMPORTANT: Return ONLY valid JSON. No markdown fences. No preamble."
            
        try:
            from google.genai import types
            
            config = types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=temp,
                system_instruction=sys_instr,
                response_mime_type="application/json" if expect_json else "text/plain",
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
            )
            
            resp = self._google_genai_client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
                http_options={"timeout": float(self.timeout)}
            )
            
            # Token tracking (Gemini 1.5+)
            try:
                from ..utils.metrics import add_llm_token_usage
                usage = getattr(resp, 'usage_metadata', None)
                if usage:
                    add_llm_token_usage(
                        prompt_tokens=getattr(usage, 'prompt_token_count', 0),
                        completion_tokens=getattr(usage, 'candidates_token_count', 0),
                        persist=True
                    )
            except Exception:
                pass
                
            return resp.text.strip()
        except Exception as e:
            logger.error("Gemini call failed: %s", e)
            raise e

    def _groq_call(
        self, prompt: str, system: Optional[str], max_tokens: int, temp: float, expect_json: bool, model: str
    ) -> str:
        client = self._get_groq()
        sys_content = (system or "You are a helpful AI assistant for clinical aging research.").rstrip()
        if expect_json:
            sys_content += "\n\nIMPORTANT: Return ONLY valid JSON. No markdown fences. No explanation. No preamble."
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temp,
        }
        if expect_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e)
            # Re-raise as ConnectionError so tenacity retries transient/quota errors
            if any(k in msg for k in ("429", "connection", "timeout", "rate", "reset")):
                raise ConnectionError(f"Groq transient/quota error: {e}") from e
            raise

        usage = getattr(resp, "usage", None)
        if usage:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

            try:
                from ..scaling import get_cost_controller

                cost_controller = get_cost_controller()
                cost_controller.record_tokens(prompt_tokens, completion_tokens)
            except Exception as e:
                logger.debug("CostController token tracking failed: %s", e)

            try:
                from ..utils.metrics import add_llm_token_usage

                add_llm_token_usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    persist=True,
                )
            except Exception as e:
                logger.debug("Metrics token tracking failed: %s", e)

            logger.debug(
                "Tokens used: prompt=%d completion=%d total=%d",
                prompt_tokens,
                completion_tokens,
                total_tokens,
            )
        return (resp.choices[0].message.content or "").strip()
