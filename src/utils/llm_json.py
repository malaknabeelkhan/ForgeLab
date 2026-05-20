"""
Robust LLM JSON parser.
Handles markdown fences, leading/trailing prose, truncated JSON.
Used everywhere instead of the brittle split("```")[1] pattern from the original.
"""
from __future__ import annotations

import json
import re
from typing import Any

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.DOTALL)


def _extract_first_json_block(s: str) -> str:
    s = s.strip()
    s = _CODE_FENCE_RE.sub("", s).strip()
    start_candidates = [s.find("{"), s.find("[")]
    start_candidates = [i for i in start_candidates if i != -1]
    if not start_candidates:
        return s
    start = min(start_candidates)
    opening = s[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return s[start: i + 1]
    return s[start:]


def parse_llm_json(text: str) -> Any:
    """Parse JSON from LLM response — handles fences and surrounding prose."""
    candidate = _extract_first_json_block(text)
    return json.loads(candidate)


def parse_llm_json_safe(text: str, default: Any = None) -> Any:
    """Like parse_llm_json but returns default instead of raising."""
    try:
        return parse_llm_json(text)
    except Exception:
        return default
