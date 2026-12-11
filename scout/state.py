"""The graph state: everything the agent knows, passed between nodes.

Each node returns only the keys it changes. Keys with an `Annotated[..., reducer]` type are
merged with that reducer instead of being overwritten (e.g. lists that grow across steps,
or results arriving from parallel batches).
"""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .schemas import BatchResult, HiringRequest, MarketBrief, MarketMetrics, Posting, QA, SearchPlan


class ScoutState(TypedDict, total=False):
    # 1. Intake ----------------------------------------------------------------------------
    raw_request: str  # the user's request exactly as typed
    request: HiringRequest  # structured version: role, location, seniority, work mode, currency
    user_prefs: dict  # remembered from earlier runs via the LangGraph Store (long-term memory)

    # 2. Clarification (human-in-the-loop) ---------------------------------------------------
    is_clear: bool  # set by assess_request; drives the clarify-or-skip edge
    pending_questions: list[str]  # questions to show the user at the pause
    clarifications: Annotated[list[QA], operator.add]  # every question asked + answer given
    clarify_rounds: int  # how many times we have paused (capped)
    assumptions: Annotated[list[str], operator.add]  # assumptions made instead of asking

    # 3. Plan & fetch ---------------------------------------------------------------------
    plan: SearchPlan  # titles, location, country, date range, target count
    fetch_messages: Annotated[list[AnyMessage], add_messages]  # tool-calling chat for this round
    postings: list[Posting]  # unique postings so far (deduped across rounds)
    relevant_count: int  # postings whose title matches the role (cheap pre-filter)
    total_available: Optional[int]  # Adzuna's reported match count, if any
    fetch_attempt: int  # 0 = first search; 1-2 = broadened retries
    warnings: Annotated[list[str], operator.add]  # API errors, thin data, anything the brief should mention

    # 4. Analyse --------------------------------------------------------------------------
    batch_results: Annotated[list[BatchResult], operator.add]  # one per parallel batch
    metrics: MarketMetrics  # all numbers, computed by code from the postings

    # 5. Output ---------------------------------------------------------------------------
    brief: MarketBrief
    brief_markdown: str


class BatchState(TypedDict):
    """Payload sent to one parallel `analyse_batch` run via the Send API."""

    batch_id: int
    postings: list[Posting]
    request: HiringRequest
