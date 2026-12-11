"""End-to-end graph tests with a fake LLM and a fake jobs API (no keys, no network)."""

import uuid
from dataclasses import replace

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.config import Settings
from scout.graph import build_graph
from scout.schemas import MarketBrief
from tests.fakes import FakeJobsClient, FakeLLM

SETTINGS = Settings(llm_model="fake", adzuna_app_id="x", adzuna_app_key="y", min_postings=30,
                    target_postings=250, max_tool_calls_per_round=10, batch_size=50)


def run(graph, request, resume_values=(), **configurable):
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), **configurable}}
    out = graph.invoke({"raw_request": request}, cfg)
    interrupts = []
    for value in resume_values:
        interrupts.append(out["__interrupt__"][0].value)
        out = graph.invoke(Command(resume=value), cfg)
    return out, interrupts, cfg


def test_clear_request_goes_straight_through():
    llm, jobs = FakeLLM(), FakeJobsClient(per_query=60)
    graph = build_graph(llm=llm, jobs_client=jobs, settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")

    assert "__interrupt__" not in out
    brief: MarketBrief = out["brief"]
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.fetch_retries_used == 0
    assert jobs.calls[0]["country"] == "in"
    # confidence + counts come from code, and an insight citing only unknown facts is dropped
    assert all(i.confidence in {"High", "Medium", "Low"} for i in brief.insights)
    assert len(brief.insights) == 3
    assert brief.insights[2].fact_ids == ["S1"]
    # lead skills are filtered to skills we actually counted ("Cobol" removed)
    assert "Cobol" not in brief.recommendations.lead_skills and "SQL" in brief.recommendations.lead_skills
    assert brief.recommendations.salary_band is not None
    assert brief.metrics.relevant < brief.metrics.fetched_unique  # "Sales Executive" postings filtered out
    MarketBrief.model_validate_json(brief.model_dump_json())  # JSON round-trips
    assert "## Hiring outlook" in out["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_on_same_thread():
    graph = build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(), settings=SETTINGS)
    out, interrupts, cfg = run(graph, "Engineer, Texas", resume_values=[["Software", "Austin"]])

    assert interrupts[0]["type"] == "clarify"
    assert 1 <= len(interrupts[0]["questions"]) <= 3
    qa = out["brief"].run_notes.questions_asked
    assert [a.answer for a in qa] == ["Software", "Austin"]
    assert out["request"].role == "Software Engineer"
    # the checkpointer kept the paused run: state history exists for this thread
    assert len(list(graph.get_state_history(cfg))) > 5


def test_vague_answers_stop_after_max_rounds_with_assumption():
    graph = build_graph(llm=FakeLLM(always_vague=True), jobs_client=FakeJobsClient(), settings=SETTINGS)
    out, interrupts, _ = run(graph, "Engineer, Texas", resume_values=["not sure", "any"])

    assert len(interrupts) == 2  # max_clarify_rounds
    assert "brief" in out
    assert any("still unclear" in a for a in out["brief"].run_notes.assumptions)


def test_too_few_postings_broadens_twice_then_continues():
    jobs = FakeJobsClient(per_query=6)
    graph = build_graph(llm=FakeLLM(), jobs_client=jobs, settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")

    brief = out["brief"]
    assert brief.run_notes.fetch_retries_used == 2
    assert {c["max_days_old"] for c in jobs.calls} == {30, 60, 90}
    assert any(c["distance_km"] == 150 for c in jobs.calls)
    assert any("Only" in w and "relevant postings" in w for w in brief.run_notes.warnings)
    assert all(i.confidence == "Low" for i in brief.insights)


def test_more_than_200_postings_are_batched_in_parallel():
    llm = FakeLLM(pages=3)
    graph = build_graph(llm=llm, jobs_client=FakeJobsClient(per_query=150), settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")

    n = out["metrics"].fetched_unique
    assert n > 200
    assert len(out["batch_results"]) == -(-n // 50)
    assert llm.calls["BatchExtraction"] == len(out["batch_results"])
    assert out["metrics"].analysed == out["metrics"].relevant


def test_api_failures_do_not_crash():
    graph = build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(always_fail=True), settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")

    brief = out["brief"]
    assert brief.metrics.relevant == 0
    assert brief.hiring_outlook.label == "Hard to fill"
    assert any("Jobs API call failed" in w for w in brief.run_notes.warnings)


def test_transient_api_error_is_reported_but_run_completes():
    graph = build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(per_query=60, fail_first=1), settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")
    assert out["metrics"].relevant > 0
    assert any("rate limited" in w for w in out["brief"].run_notes.warnings)


def test_model_making_no_tool_calls_is_handled():
    graph = build_graph(llm=FakeLLM(lazy_fetch=True), jobs_client=FakeJobsClient(), settings=SETTINGS)
    out, _, _ = run(graph, "Data Analyst, Bangalore")
    assert out["brief"].run_notes.fetch_retries_used == 2
    assert out["metrics"].relevant == 0


def test_plan_review_pause_applies_edits():
    jobs = FakeJobsClient()
    graph = build_graph(llm=FakeLLM(), jobs_client=jobs, settings=SETTINGS)
    out, interrupts, _ = run(graph, "Data Analyst, Bangalore", resume_values=[{"title_variants": ["bi analyst"]}],
                             review_plan=True)
    assert interrupts[0]["type"] == "review_plan"
    assert {c["what"] for c in jobs.calls} == {"bi analyst"}


def test_tool_call_budget_is_enforced():
    jobs = FakeJobsClient(per_query=150)
    settings = replace(SETTINGS, max_tool_calls_per_round=3)
    graph = build_graph(llm=FakeLLM(pages=3), jobs_client=jobs, settings=settings)
    run(graph, "Data Analyst, Bangalore")
    assert len(jobs.calls) == 3


def test_long_term_memory_remembers_currency():
    store = InMemoryStore()
    graph = build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(), settings=SETTINGS, store=store)
    from scout.nodes import PREFS_NAMESPACE
    store.put((PREFS_NAMESPACE, "maanav"), "prefs", {"currency": "INR"})
    out, _, _ = run(graph, "Data Analyst, Bangalore", user_id="maanav")
    assert out["user_prefs"] == {"currency": "INR"}
    assert out["request"].currency == "INR"
