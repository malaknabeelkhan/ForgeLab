"""ClinicalTrials.gov API v2 client with 403-backoff and circuit breaker support."""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ClinicalTrialsGovClient:
    _forbidden_until: float = 0.0   # class-level global backoff for 403

    def __init__(
        self,
        base_url: str = "https://clinicaltrials.gov/api/v2/studies",
        timeout_seconds: int = 30,
        max_retries: int = 2,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        circuit_breaker_registry: Optional[Any] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout  = timeout_seconds
        self.user_agent = user_agent
        self._circuit_breaker_registry = circuit_breaker_registry

    def search(self, condition: str, count: int = 10) -> list[dict[str, Any]]:
        if self._circuit_breaker_registry:
            try:
                return self._circuit_breaker_registry.call(
                    "clinical_trials_gov", self._search_impl, condition, count)
            except Exception:
                return []
        return self._search_impl(condition, count)

    def _search_impl(self, condition: str, count: int) -> list[dict[str, Any]]:
        if time.time() < ClinicalTrialsGovClient._forbidden_until:
            logger.debug("CT.gov 403 backoff active")
            return []
        try:
            import requests
        except ImportError:
            return []

        # Simplify headers to match working test_ctgov2.py exactly
        headers = {
            "Accept": "application/json",
        }

        try:
            r = requests.get(
                self.base_url,
                params={"query.cond": condition, "pageSize": 3, "format": "json"},
                headers=headers,
                timeout=self.timeout
            )
            if r.status_code == 403:
                # Log failure, but don't stop the system
                ClinicalTrialsGovClient._forbidden_until = time.time() + 300 # Longer backoff for persistent 403
                logger.warning("CT.gov 403 - Access denied. Pivot to PubMed recommended.")
                return []
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            logger.warning("CT.gov search failed: %s", e)
            from ..utils.metrics import increment_api_errors
            increment_api_errors()
            return []
        from ..utils.metrics import increment_api_calls
        increment_api_calls()
        out = []
        for s in (data.get("studies") or [])[:count]:
            proto = s.get("protocolSection", {}) or {}
            ident = proto.get("identificationModule", {}) or {}
            cond  = proto.get("conditionsModule", {}) or {}
            out.append({
                "nct_id":      ident.get("nctId"),
                "brief_title": ident.get("briefTitle"),
                "conditions":  cond.get("conditions", []),
                "source":      "ClinicalTrials.gov",
            })
        return out
