"""Tavily web search client (optional — returns empty list if API key not set)."""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TavilyClient:
    def __init__(self, api_key_env: str = "TAVILY_API_KEY",
                 timeout_seconds: int = 30, max_results: int = 5) -> None:
        self.api_key  = os.environ.get(api_key_env, "")
        self.timeout  = timeout_seconds
        self.max_results = max_results

    def search(self, query: str, max_results: Optional[int] = None) -> list[dict[str, Any]]:
        if not self.api_key:
            return []
        try:
            import httpx
        except ImportError:
            return []
        n = max_results or self.max_results
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.post("https://api.tavily.com/search",
                                json={"api_key": self.api_key, "query": query,
                                      "search_depth": "basic", "max_results": n})
                r.raise_for_status()
                return [{"title": x.get("title", ""), "url": x.get("url", ""),
                         "content": x.get("content", "")[:500], "source": "tavily"}
                        for x in r.json().get("results", [])[:n]]
        except Exception as e:
            logger.warning("Tavily search failed: %s", e)
            return []


def get_web_search_client() -> Optional[TavilyClient]:
    try:
        from ..settings import get_settings
        s = get_settings()
        if not s.external_apis.tavily_enabled:
            return None
        key = os.environ.get(s.external_apis.tavily_api_key_env, "")
        if not key:
            return None
        return TavilyClient(api_key_env=s.external_apis.tavily_api_key_env)
    except Exception:
        return None
