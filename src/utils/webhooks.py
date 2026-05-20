"""Webhook notifications: POST CURE_FINDING events to external URLs (Slack, etc.)."""
from __future__ import annotations

import json
import logging
import threading
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)


def _post_url(url: str, payload: dict[str, Any], timeout: int = 10) -> None:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=timeout)
    except Exception as e:
        logger.warning("Webhook POST to %s failed: %s", url, e)


def notify_cure_finding(cure: str, confidence: float, source: str = "general",
                        meta: dict[str, Any] | None = None) -> None:
    """Fire-and-forget POST to all configured webhook URLs."""
    try:
        from ..settings import get_settings
        urls = getattr(get_settings().notifications, "cure_finding_webhook_urls", []) or []
    except Exception:
        return
    if not urls:
        return
    payload = {"event": "CURE_FINDING", "cure": cure, "confidence": confidence,
                "source": source, "meta": meta or {}}
    for url in urls:
        threading.Thread(target=_post_url, args=(url, payload), daemon=True).start()
