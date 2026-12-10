"""Minimal Firecrawl v2 REST client (search / scrape / map).

Credits (Firecrawl pricing):
  search : 2 credits per 10 results (+1 per result if page content is scraped)
  scrape : 1 credit per page
  map    : 1 credit per call

Free plan: 1,000 credits/month and about 10 requests/min per endpoint,
so calls are spaced out by `min_interval_s` per endpoint.
"""
from __future__ import annotations

import math
import threading
import time
from typing import List, Optional

import requests


class FirecrawlError(RuntimeError):
    pass


class FirecrawlOutOfCredits(BaseException):
    """HTTP 402. BaseException on purpose: it passes through 'except FirecrawlError/Exception'
    blocks, so a run stops instead of failing (and caching failures) company after company."""


class FirecrawlClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.firecrawl.dev/v2",
        min_interval_s: float = 6.5,
        max_retries: int = 3,
        timeout_s: float = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._last_call: dict = {}
        self.credits_used = 0
        self.requests_made = 0

    # ---------- internals ----------

    def _throttle(self, endpoint: str) -> None:
        with self._lock:
            wait = self._last_call.get(endpoint, 0) + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call[endpoint] = time.monotonic()

    def _post(self, endpoint: str, body: dict) -> dict:
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle(endpoint)
            try:
                r = self.session.post(f"{self.base_url}/{endpoint}", json=body, timeout=self.timeout_s)
            except requests.RequestException as e:
                last_err = e
                time.sleep(5 * attempt)
                continue
            self.requests_made += 1

            if r.status_code == 402:
                raise FirecrawlOutOfCredits("Firecrawl is out of credits (402)")
            if r.status_code == 401:
                raise FirecrawlError("Firecrawl: invalid API key (401)")
            if r.status_code >= 500 and "SCRAPE_SITE_ERROR" in r.text:
                # the target site itself failed to load; retrying the same URL rarely helps
                raise FirecrawlError(f"site failed to load: {r.text[:200]}")
            if r.status_code == 429 or r.status_code >= 500:
                last_err = FirecrawlError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(15 * attempt)  # rate limited / server error -> back off
                continue
            if r.status_code >= 400:
                raise FirecrawlError(f"HTTP {r.status_code}: {r.text[:300]}")

            data = r.json()
            if data.get("success") is False:
                raise FirecrawlError(f"Firecrawl error: {data.get('error') or data}")
            return data
        raise FirecrawlError(f"Firecrawl {endpoint} failed after {self.max_retries} tries: {last_err}")

    # ---------- public ----------

    def search(
        self,
        query: str,
        limit: int = 5,
        country: str = "IN",
        tbs: Optional[str] = None,
        scrape: bool = True,
    ) -> List[dict]:
        """Web search. Each result: url, title, description (+ markdown if scrape=True)."""
        body = {
            "query": query[:500],
            "limit": limit,
            "sources": [{"type": "web"}],
            "country": country,
        }
        if tbs:
            body["tbs"] = tbs
        if scrape:
            body["scrapeOptions"] = {"formats": [{"type": "markdown"}], "onlyMainContent": True}

        data = self._post("search", body)
        results = (data.get("data") or {}).get("web") or []
        used = data.get("creditsUsed")
        if used is None:  # estimate if the API didn't report it
            used = 2 * math.ceil(max(limit, 1) / 10) + (len(results) if scrape else 0)
        self.credits_used += used
        return results

    def scrape(self, url: str, timeout_ms: int = 30000, only_main_content: bool = True) -> dict:
        """One page -> {'markdown': ..., 'metadata': {...}}.
        only_main_content=False keeps header/footer (needed to catch footer emails)."""
        body = {"url": url, "formats": ["markdown"], "onlyMainContent": only_main_content,
                "timeout": timeout_ms}
        data = self._post("scrape", body)
        self.credits_used += data.get("creditsUsed") or 1
        return data.get("data") or {}

    def map(self, url: str, search: Optional[str] = None, limit: int = 200) -> List[dict]:
        """List a site's URLs. Each link: {'url', 'title'?, 'description'?}."""
        body = {"url": url, "limit": limit}
        if search:
            body["search"] = search
        data = self._post("map", body)
        self.credits_used += data.get("creditsUsed") or 1
        links = data.get("links") or []
        # tolerate plain-string links too
        return [l if isinstance(l, dict) else {"url": l} for l in links]