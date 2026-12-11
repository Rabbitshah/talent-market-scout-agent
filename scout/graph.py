"""Wire the nodes into a LangGraph StateGraph.

    START -> intake -> assess_request --(clear?)--> plan_search -> review_plan -> fetch_agent <-> tools
                         ^          \\--(no)--> clarify [interrupt] --/                 |
                         \\_________________________________________/                   v
                                                         broaden_search <--(too few)-- collect_postings
                                                                |                        | (enough, or 2 retries used)
                                                                v                        v
                                                           fetch_agent           analyse_batch x N (Send, parallel)
                                                                                         v
                                                                     aggregate -> write_brief -> END
"""

from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .adzuna import AdzunaClient, JobsClient
from .config import Settings, get_settings
from . import schemas
from .llm import LLM
from .nodes import ScoutNodes, make_route_after_collect, route_after_assess, route_after_fetch_agent
from .state import ScoutState
from .tools import make_search_jobs_tool


def build_graph(
    llm: Optional[LLM] = None,
    jobs_client: Optional[JobsClient] = None,
    settings: Optional[Settings] = None,
    checkpointer=None,
    store=None,
):
    """Build and compile the agent. llm and jobs_client can be swapped for fakes in tests."""
    settings = settings or get_settings()
    llm = llm or LLM.from_settings(settings)
    jobs_client = jobs_client or AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key)
    search_jobs = make_search_jobs_tool(jobs_client)
    n = ScoutNodes(llm, search_jobs, settings)

    g = StateGraph(ScoutState)
    g.add_node("intake", n.intake)
    g.add_node("assess_request", n.assess_request)
    g.add_node("clarify", n.clarify)
    g.add_node("plan_search", n.plan_search)
    g.add_node("review_plan", n.review_plan)
    g.add_node("fetch_agent", n.fetch_agent)
    g.add_node("tools", ToolNode([search_jobs], messages_key="fetch_messages"))
    g.add_node("collect_postings", n.collect_postings)
    g.add_node("broaden_search", n.broaden_search)
    g.add_node("analyse_batch", n.analyse_batch)
    g.add_node("aggregate", n.aggregate)
    g.add_node("write_brief", n.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: clarify or skip
    g.add_conditional_edges("assess_request", route_after_assess, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_request")  # re-assess with the answers (handles vague answers)
    g.add_edge("plan_search", "review_plan")
    g.add_edge("review_plan", "fetch_agent")
    # Tool-calling loop
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "collect_postings"])
    g.add_edge("tools", "fetch_agent")
    # Decision 2: enough postings, or broaden and fetch again (max 2 retries); then parallel batches
    g.add_conditional_edges("collect_postings", make_route_after_collect(settings),
                            ["broaden_search", "analyse_batch", "aggregate"])
    g.add_edge("broaden_search", "fetch_agent")
    g.add_edge("analyse_batch", "aggregate")  # waits for every parallel batch before running
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=_serializer()), store=store)


def _serializer() -> JsonPlusSerializer:
    """Tell the checkpointer our Pydantic state classes are safe to load back when a run resumes."""
    names = [n for n, obj in vars(schemas).items() if isinstance(obj, type) and issubclass(obj, schemas.BaseModel)
             and obj.__module__ == schemas.__name__]
    return JsonPlusSerializer(allowed_msgpack_modules=[(schemas.__name__, n) for n in names])
