"""The jobs API exposed to the model as a LangChain tool.

The model decides which titles to search and how many pages to read. To save tokens it only sees
a short summary of each call (`content`); the full postings travel alongside as the tool message's
`artifact`, which the `collect_postings` node reads. That is what response_format="content_and_artifact" does.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from langchain_core.tools import tool

from .adzuna import AdzunaError, JobsClient


def make_search_jobs_tool(client: JobsClient):
    @tool(response_format="content_and_artifact")
    def search_jobs(
        what: str,
        where: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
        distance_km: Optional[int] = None,
    ):
        """Search live job postings on Adzuna. Returns up to 50 postings per page.

        Args:
            what: Job title keywords, e.g. "data analyst".
            where: Location text, e.g. "Bangalore" or "Texas". Empty string for the whole country.
            country: Two-letter Adzuna country code, e.g. "in", "us", "gb".
            page: Results page, starting at 1. Ask for the next page to get more postings.
            max_days_old: Only postings created within this many days.
            distance_km: Optional search radius around `where`, in km.
        """
        try:
            result = client.search(
                what=what, where=where, country=country, page=page,
                max_days_old=max_days_old, distance_km=distance_km,
            )
        except AdzunaError as exc:
            # Errors go back to the model as text so it can adapt (e.g. stop or try another query);
            # they never crash the graph.
            return f"ERROR for what={what!r} page={page}: {exc}", {"postings": [], "total": None, "error": str(exc)}

        n = len(result.postings)
        pages = -(-result.total_count // 50) if result.total_count else 0
        titles = Counter(p.title for p in result.postings).most_common(5)
        summary = (
            f"what={what!r} where={where!r} page={page}: {n} postings returned; "
            f"Adzuna reports {result.total_count} total matches (~{pages} pages). "
            f"Most common titles: {', '.join(f'{t} ({c})' for t, c in titles) or 'none'}."
        )
        return summary, {
            "postings": [p.model_dump(mode="json") for p in result.postings],
            "total": result.total_count,
            "error": None,
        }

    return search_jobs
