"""Pydantic models.

Two kinds live here:
- LLM output schemas (RequestAssessment, SearchPlanDraft, BatchExtraction, BriefDraft):
  the model is forced to fill these through `with_structured_output`, so we never parse free text.
- Data and result models (Posting, MarketMetrics, MarketBrief ...): built by our own code.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- request & clarification
class HiringRequest(BaseModel):
    """What the user wants to hire, as understood so far."""

    role: str = Field(default="", description="Job role, e.g. 'Data Analyst'. Empty if not given.")
    location: str = Field(default="", description="City, region or country. Empty if not given.")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, mid, senior, lead")
    work_mode: Optional[Literal["remote", "hybrid", "on-site"]] = None
    currency: Optional[str] = Field(default=None, description="ISO code, ONLY if the user explicitly asked for pay in a currency. Otherwise null. Never guess it from the location.")


class RequestAssessment(BaseModel):
    """LLM output: the parsed request plus whether it is clear enough to search."""

    request: HiringRequest
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    ambiguities: list[str] = Field(default_factory=list, description="What is unclear, one per item.")
    questions: list[str] = Field(
        default_factory=list, max_length=3, description="1-3 short, targeted questions. Empty if clear."
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions you are making to proceed, e.g. 'Texas = whole state'.",
    )


class QA(BaseModel):
    question: str
    answer: str


# ---------------------------------------------------------------- search plan
ADZUNA_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
}


class SearchPlanDraft(BaseModel):
    """LLM output: how to search. Validated and clamped in code."""

    title_variants: list[str] = Field(
        min_length=1, max_length=4, description="2-4 job titles employers actually use for this role."
    )
    where: str = Field(description="Location text for the jobs API, e.g. 'Bangalore' or 'Texas'.")
    country: str = Field(description="Two-letter Adzuna country code, e.g. 'in', 'us', 'gb'.")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Only postings this recent.")
    rationale: str = Field(default="", description="One line on why these titles and filters.")


class SearchPlan(SearchPlanDraft):
    target_postings: int
    distance_km: Optional[int] = None  # set when broadening
    attempt: int = 0  # 0 = first search, 1-2 = broadened


# ---------------------------------------------------------------- postings
class Posting(BaseModel):
    """One job posting, normalised from the Adzuna response."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    created: Optional[datetime] = None
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # Adzuna's own estimate, not disclosed by the employer
    contract_time: Optional[str] = None
    url: str = ""
    matched_query: str = ""  # which title variant found it


class PostingAnalysis(BaseModel):
    posting_id: str
    relevant: bool = Field(description="False if the job is clearly a different role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills/tools explicitly asked for, canonical names (e.g. 'PostgreSQL', not 'postgres').",
    )


class BatchExtraction(BaseModel):
    """LLM output for one batch of postings."""

    items: list[PostingAnalysis]


class BatchResult(BaseModel):
    batch_id: int
    posting_ids: list[str]
    analyses: list[PostingAnalysis] = Field(default_factory=list)
    error: Optional[str] = None


# ---------------------------------------------------------------- computed metrics
class Fact(BaseModel):
    """A number computed by code from the postings. Insights must cite these by id."""

    id: str
    text: str
    n_postings: int  # how many postings this number rests on
    kind: Literal["demand", "pay", "skills", "titles"]


class PayStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    n_disclosed: int
    disclosure_share: float
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    n_converted: int = 0  # hourly/daily/monthly values converted to annual
    n_outliers_dropped: int = 0
    n_predicted_excluded: int = 0


class MarketMetrics(BaseModel):
    fetched_unique: int
    relevant: int
    analysed: int
    total_available: Optional[int] = None  # Adzuna's own count of matches
    share_last_7d: Optional[float] = None
    share_last_14d: Optional[float] = None
    median_age_days: Optional[float] = None
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    top_titles: list[tuple[str, int]] = Field(default_factory=list)
    top_skills: list[tuple[str, int]] = Field(default_factory=list)
    pay: Optional[PayStats] = None
    facts: list[Fact] = Field(default_factory=list)


# ---------------------------------------------------------------- brief
class InsightDraft(BaseModel):
    statement: str = Field(description="One specific finding. Use the numbers from the facts you cite.")
    fact_ids: list[str] = Field(min_length=1, description="Ids of the facts this finding rests on.")


class BriefDraft(BaseModel):
    """LLM output. Numbers, confidence tags and the salary band are filled in by code afterwards."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=1, max_length=7)
    suggested_title: str = Field(description="Job title to advertise, ideally one employers already use.")
    lead_skills: list[str] = Field(min_length=1, max_length=6, description="Skills to lead the JD with.")
    outlook: Outlook
    outlook_reason: str = Field(description="One line, citing the evidence.")


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    posting_count: int
    fact_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float  # 25th percentile
    median: float
    high: float  # 75th percentile
    based_on_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: str = ""
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = Field(default_factory=list)
    search_plan: Optional[SearchPlan] = None
    fetch_retries_used: int = 0
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    model: str = ""
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    metrics: Optional[MarketMetrics] = None
