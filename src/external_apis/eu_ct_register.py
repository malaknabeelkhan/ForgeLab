"""EU Clinical Trials Register client — HTML-scraping fallback."""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


class EUCTRegisterClient:
    def __init__(self, base_url: str = "https://www.clinicaltrialsregister.eu/ctr-search/search",
                 timeout_seconds: int = 30, max_retries: int = 2,
                 circuit_breaker_registry: Optional[Any] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout  = timeout_seconds
        self._cbr = circuit_breaker_registry

    def search(self, query: str, count: int = 10) -> list[dict[str, Any]]:
        if self._cbr:
            try:
                return self._cbr.call("eu_ct_register", self._search_impl, query, count)
            except Exception:
                return []
        return self._search_impl(query, count)

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        try:
            import httpx
        except ImportError:
            return []
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                r = client.get(self.base_url, params={"query": query},
                               headers={"Accept": "application/json"})
                r.raise_for_status()
                if "json" in r.headers.get("content-type", ""):
                    data = r.json()
                    trials = data if isinstance(data, list) else data.get("trials", [])
                    return [{"eudract_id": t.get("eudractId"),
                             "title": t.get("title", ""),
                             "condition": t.get("condition", ""),
                             "source": "EU_CT_Register"}
                            for t in trials[:count] if isinstance(t, dict)]
                # HTML fallback
                out = []
                for m in re.finditer(r"EudraCT\s*Number[:\s]+(\d{4}-\d{6}-\d{2})", r.text, re.I):
                    out.append({"eudract_id": m.group(1), "title": query,
                                "condition": query, "source": "EU_CT_Register"})
                    if len(out) >= count:
                        break
                return out
        except Exception as e:
            logger.warning("EU CTR search failed: %s", e)
            return []
