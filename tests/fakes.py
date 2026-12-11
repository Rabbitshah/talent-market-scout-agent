"""Offline stand-ins for the LLM and the Adzuna API, so the graph logic can be tested without keys."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from scout.adzuna import AdzunaError, SearchResult
from scout.llm import LLM
from scout.schemas import (
    BatchExtraction, BriefDraft, HiringRequest, InsightDraft, PostingAnalysis, Posting, RequestAssessment,
    SearchPlanDraft,
)

SKILL_WORDS = ["SQL", "Python", "Excel", "Power BI", "Tableau", "postgres", "PostgreSQL", "AWS", "Communication"]


class FakeJobsClient:
    """Returns synthetic postings. `per_query` = how many postings exist for each title searched."""

    def __init__(self, per_query: int = 60, fail_first: int = 0, always_fail: bool = False, hourly_share=0.2):
        self.per_query, self.fail_first, self.always_fail = per_query, fail_first, always_fail
        self.hourly_share = hourly_share
        self.calls: list[dict] = []

    def search(self, *, what, where, country, page=1, max_days_old=30, distance_km=None):
        self.calls.append(dict(what=what, where=where, country=country, page=page,
                               max_days_old=max_days_old, distance_km=distance_km))
        if self.always_fail or len(self.calls) <= self.fail_first:
            raise AdzunaError("rate limited (HTTP 429)")
        start = (page - 1) * 50
        n = max(0, min(50, self.per_query - start))
        now = datetime.now(timezone.utc)
        postings = []
        for i in range(start, start + n):
            hourly = (i % 10) < self.hourly_share * 10
            salary = (30 + i % 20) if hourly else (60_000 + (i % 30) * 1_000)
            skills = [SKILL_WORDS[j % len(SKILL_WORDS)] for j in (i, i + 3, i + 5)]
            postings.append(Posting(
                id=f"{what}-{i}", title=f"{what.title()}" if i % 7 else "Sales Executive",
                company=f"Company {i % 12}", location=where or country.upper(),
                created=now - timedelta(days=i % 25),
                description=("Pay $" + str(salary) + " per hour. " if hourly else "") + "Needs " + ", ".join(skills) + f". Ref {i}.",
                salary_min=salary if i % 3 else None, salary_max=salary if i % 3 else None,
                salary_is_predicted=(i % 11 == 0), matched_query=what,
            ))
        return SearchResult(postings=postings, total_count=self.per_query)


def _text(messages) -> str:
    return "\n".join(m.content for m in messages if isinstance(m.content, str))


class FakeLLM(LLM):
    """Answers each structured-output schema with a deterministic, rule-based response."""

    def __init__(self, always_vague: bool = False, lazy_fetch: bool = False, pages: int = 1):
        super().__init__(main=None, name="fake-llm")
        self.pages = pages
        self.always_vague = always_vague
        self.lazy_fetch = lazy_fetch
        self.calls: dict[str, int] = {}

    def structured(self, schema):
        def run(messages):
            self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
            return getattr(self, f"_{schema.__name__}")(_text(messages))
        return RunnableLambda(run)

    def with_tools(self, tools):
        return RunnableLambda(self._fetch)

    # ---- schema handlers
    def _RequestAssessment(self, text):
        req_line = re.search(r"Hiring request: (.*)", text).group(1)
        role, _, loc = req_line.partition(",")
        role, loc = role.strip(), loc.strip()
        answered = "Clarifications so far" in text
        if role.lower() == "engineer" and (not answered or self.always_vague):
            return RequestAssessment(
                request=HiringRequest(role=role, location=loc), is_clear=False,
                ambiguities=["engineer type", "Texas scope"],
                questions=["Which kind of engineer: software, civil or mechanical?",
                           "Whole of Texas, or one city such as Austin or Houston?"],
            )
        if role.lower() == "engineer":
            role, loc = "Software Engineer", "Austin, Texas"
        return RequestAssessment(request=HiringRequest(role=role, location=loc), is_clear=True,
                                 assumptions=["Vague answer, assumed software engineer"] if self.always_vague else [])

    def _SearchPlanDraft(self, text):
        req = json.loads(re.search(r"Request: (\{.*\})", text).group(1))
        country = "in" if "Bangalore" in req["location"] else "us"
        return SearchPlanDraft(title_variants=[req["role"].lower(), f"junior {req['role'].lower()}"],
                               where=req["location"].split(",")[0], country=country, max_days_old=30)

    def _BatchExtraction(self, text):
        items = []
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            p = json.loads(line)
            skills = [s for s in SKILL_WORDS if s.lower() in p["description"].lower()]
            items.append(PostingAnalysis(posting_id=p["id"], relevant="Sales" not in p["title"], skills=skills))
        return BatchExtraction(items=items)

    def _BriefDraft(self, text):
        ids = re.findall(r"^\[(\w+)\]", text, re.M)
        return BriefDraft(
            summary="Demand is steady with pay disclosed by most employers.",
            insights=[InsightDraft(statement="Volume is healthy.", fact_ids=["D1"]),
                      InsightDraft(statement="Pay median is solid.", fact_ids=[i for i in ids if i.startswith("P")] or ["D1"]),
                      InsightDraft(statement="SQL leads.", fact_ids=["S1", "NOPE"]),
                      InsightDraft(statement="Made up.", fact_ids=["X9"])],
            suggested_title="Data Analyst", lead_skills=["sql", "Python", "Cobol"],
            outlook="Competitive", outlook_reason="Many employers are hiring.",
        )

    # ---- tool-calling agent
    def _fetch(self, messages):
        tool_results = [m for m in messages if isinstance(m, ToolMessage)]
        if self.lazy_fetch or tool_results:
            return AIMessage(content="done")
        plan = json.loads(re.search(r"Search plan:\n(\{.*\})", messages[0].content).group(1))
        calls = [{"name": "search_jobs", "id": f"call_{i}", "args": {
            "what": t, "where": plan["where"], "country": plan["country"], "page": page,
            "max_days_old": plan["max_days_old"], "distance_km": plan.get("distance_km")}}
            for i, (t, page) in enumerate((t, pg) for t in plan["title_variants"] for pg in range(1, self.pages + 1))]
        return AIMessage(content="", tool_calls=calls)
