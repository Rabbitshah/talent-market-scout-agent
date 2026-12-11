"""Thin client for the Adzuna jobs search API, with retries for rate limits and timeouts.

Docs: https://developer.adzuna.com/docs/search
Endpoint: GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
"""

from __future__ import annotations

import html
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Protocol

import httpx

from .schemas import Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
MAX_PER_PAGE = 50  # Adzuna's maximum results_per_page

_TAGS = re.compile(r"<[^>]+>")


def _clean(text: Optional[str]) -> str:
    """Adzuna wraps matched words in <strong> tags and escapes HTML; strip both."""
    return html.unescape(_TAGS.sub("", text or "")).strip()


class AdzunaError(Exception):
    """Raised when a search fails for good (after retries, or a non-retryable error)."""


@dataclass
class SearchResult:
    postings: list[Posting]
    total_count: int  # how many matches Adzuna says exist for this query


class JobsClient(Protocol):
    """Anything with this method can be used as the jobs source (the real API or a test fake)."""

    def search(
        self, *, what: str, where: str, country: str, page: int = 1, max_days_old: int = 30,
        distance_km: Optional[int] = None,
    ) -> SearchResult: ...


def parse_result(raw: dict, matched_query: str = "") -> Posting:
    created = None
    if raw.get("created"):
        try:
            created = datetime.fromisoformat(raw["created"].replace("Z", "+00:00"))
        except ValueError:
            created = None
    return Posting(
        id=str(raw.get("id", "")),
        title=_clean(raw.get("title")),
        company=_clean((raw.get("company") or {}).get("display_name")) or "Unknown",
        location=_clean((raw.get("location") or {}).get("display_name")),
        created=created,
        description=_clean(raw.get("description")),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        # Adzuna returns "1" when the salary is its own model's estimate.
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_time=raw.get("contract_time"),
        url=raw.get("redirect_url", ""),
        matched_query=matched_query,
    )


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, timeout: float = 15.0, max_attempts: int = 3):
        if not app_id or not app_key:
            raise AdzunaError("ADZUNA_APP_ID and ADZUNA_APP_KEY must be set in .env")
        self.app_id, self.app_key = app_id, app_key
        self.max_attempts = max_attempts
        self.http = httpx.Client(timeout=timeout)

    def search(self, *, what, where, country, page=1, max_days_old=30, distance_km=None) -> SearchResult:
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": MAX_PER_PAGE,
            "what": what,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        if distance_km:
            params["distance"] = distance_km
        url = f"{BASE_URL}/{country}/search/{page}"

        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.http.get(url, params=params)
            except httpx.TimeoutException:
                last_error = "timed out"
            except httpx.HTTPError as exc:
                last_error = f"network error: {type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    postings = [parse_result(r, matched_query=what) for r in data.get("results", [])]
                    return SearchResult(postings=postings, total_count=int(data.get("count", 0)))
                if resp.status_code in (401, 403):
                    raise AdzunaError("Adzuna rejected the API key (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
                if resp.status_code == 400:
                    raise AdzunaError(f"Adzuna rejected the query (400): what={what!r} where={where!r}")
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code == 429:
                    last_error = "rate limited (HTTP 429)"
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit() and attempt < self.max_attempts:
                        time.sleep(min(int(retry_after), 30))
                        continue
            if attempt < self.max_attempts:
                time.sleep(2 ** attempt)  # 2s, 4s: exponential backoff
        raise AdzunaError(f"Adzuna search failed after {self.max_attempts} attempts: {last_error}")
