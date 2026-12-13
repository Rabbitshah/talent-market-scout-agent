"""Unit tests for the deterministic parts: salary normalisation, skills merging, dedupe, confidence."""

from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from scout.adzuna import parse_result
from scout.llm import LLM
from scout.metrics import compute_metrics, confidence_for, title_matches
from scout.nodes import _pair_answers, dedupe
from scout.salary import annual_salary, pay_stats
from scout.schemas import BatchResult, PostingAnalysis, Posting
from scout.skills import count_skills


def P(id, title="Data Analyst", lo=None, hi=None, desc="", predicted=False, company="Acme", days=1):
    return Posting(id=id, title=title, company=company, salary_min=lo, salary_max=hi, description=desc,
                   salary_is_predicted=predicted, created=datetime.now(timezone.utc) - timedelta(days=days))


def test_hourly_and_monthly_pay_are_annualised():
    assert annual_salary(P("1", lo=40, hi=50, desc="$40-50 per hour"), "USD") == (45 * 2080, True)
    assert annual_salary(P("2", lo=50_000, hi=70_000), "INR") == (60_000 * 12, True)  # monthly by size
    assert annual_salary(P("3", lo=900_000, hi=1_100_000, desc="10 LPA"), "INR") == (1_000_000, False)
    assert annual_salary(P("4", lo=90_000, hi=90_000, desc="annual leave"), "USD") == (90_000, False)


def test_predicted_and_missing_salaries_are_excluded():
    assert annual_salary(P("1", lo=80_000, hi=90_000, predicted=True), "USD") is None
    assert annual_salary(P("2"), "USD") is None
    stats = pay_stats([P("1", lo=80_000, hi=80_000, predicted=True), P("2"), P("3", lo=70_000, hi=70_000)], "USD")
    assert stats.n_disclosed == 1 and stats.n_predicted_excluded == 1
    assert stats.disclosure_share == pytest.approx(1 / 3)
    assert stats.median == 70_000


def test_outliers_dropped_and_quartiles():
    ps = [P(str(i), lo=v, hi=v) for i, v in enumerate([60e3, 62e3, 65e3, 66e3, 70e3, 72e3, 75e3, 80e3, 5e6])]
    s = pay_stats(ps, "USD")
    assert s.n_outliers_dropped == 1
    assert 60e3 <= s.p25 <= s.median <= s.p75 <= 80e3


def test_skill_variants_merge_and_count_once_per_posting():
    c = count_skills([["Postgres", "PostgreSQL", "postgres"], ["postgresql", "MS Excel"], ["excel", "dbt", "DBT"]])
    assert c["PostgreSQL"] == 2 and c["Excel"] == 2 and c["dbt"] == 1


def test_dedupe_by_id_and_by_title_company_location():
    a, b = P("1"), P("1")
    c = P("2", title="Data  Analyst!")  # same title/company/location as a, different id
    d = P("3", company="Other")
    assert [p.id for p in dedupe([a, b, c, d])] == ["1", "3"]


def test_title_prefilter():
    assert title_matches("Senior Data Analyst - Remote", ["data analyst"])
    assert not title_matches("Data Engineer", ["data analyst"])


def test_confidence_thresholds():
    assert confidence_for(80) == "High"
    assert confidence_for(80, "pay", disclosure_share=0.1) == "Medium"
    assert confidence_for(20) == "Medium"
    assert confidence_for(5) == "Low"


def test_metrics_facts_trace_to_postings():
    ps = [P(str(i), lo=60_000 + i * 1000, hi=60_000 + i * 1000, company=f"C{i % 3}") for i in range(20)]
    ps.append(P("x", title="Sales Rep"))
    br = [BatchResult(batch_id=0, posting_ids=[p.id for p in ps], analyses=[
        PostingAnalysis(posting_id=p.id, relevant=p.title != "Sales Rep", skills=["SQL", "sql"]) for p in ps])]
    m, relevant = compute_metrics(ps, br, ["data analyst"], "us")
    assert m.relevant == 20 and m.analysed == 20
    assert m.top_skills[0] == ("SQL", 20)
    assert {f.id for f in m.facts} >= {"D1", "D2", "D3", "T1", "P1", "P2", "S1"}
    assert m.pay.n_disclosed == 20


def test_pair_answers_shapes():
    qs = ["Which engineer?", "Which city?"]
    assert [a.answer for a in _pair_answers(qs, ["Software"])] == ["Software", "(no answer)"]
    assert [a.answer for a in _pair_answers(qs, {"Which city?": "Austin"})] == ["(no answer)", "Austin"]
    assert len(_pair_answers(qs, "software in Austin")) == 1


def test_parse_adzuna_result_strips_html():
    p = parse_result({"id": 5, "title": "<strong>Data</strong> Analyst", "company": {"display_name": "A &amp; B"},
                      "location": {"display_name": "Bangalore"}, "created": "2026-12-01T10:00:00Z",
                      "salary_min": 500000, "salary_is_predicted": "1"})
    assert p.title == "Data Analyst" and p.company == "A & B" and p.salary_is_predicted and p.id == "5"


def test_structured_output_retries_malformed_then_falls_back():
    class Out(BaseModel):
        x: int

    attempts = {"main": 0}

    class Model:
        def __init__(self, ok, key):
            self.ok, self.key = ok, key

        def with_structured_output(self, schema, **kwargs):
            def run(_):
                attempts[self.key] = attempts.get(self.key, 0) + 1
                if not self.ok:
                    Out.model_validate({"x": "not a number"})  # raises ValidationError, like a malformed reply
                return Out(x=1)
            return RunnableLambda(run)

    llm = LLM(Model(False, "main"), fallback=Model(True, "fb"))
    assert llm.structured(Out).invoke("hi").x == 1
    assert attempts["main"] == 3 and attempts["fb"] == 1
    with pytest.raises(ValidationError):
        LLM(Model(False, "solo")).structured(Out).invoke("hi")


def test_currency_kept_only_when_user_stated_it():
    from scout.nodes import _stated_currency
    assert _stated_currency("null", "Data Analyst, Bangalore") is None
    assert _stated_currency("INR", "Data Analyst, Bangalore") is None
    assert _stated_currency("INR", "Data Analyst, Bangalore, pay in rupees") == "INR"
    assert _stated_currency("usd", "show salaries in USD") == "USD"
    assert _stated_currency(None, "anything") is None
