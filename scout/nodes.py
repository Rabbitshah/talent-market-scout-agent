"""Graph nodes. Each node reads the state and returns only the keys it changes.

Routing functions (route_*) only read the state and name the next node; they never change it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.config import get_config, get_store
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Send, interrupt

from . import prompts
from .config import Settings
from .llm import LLM
from .metrics import _money, compute_metrics, confidence_for, title_matches
from .render import render_markdown
from .schemas import (
    ADZUNA_COUNTRIES, QA, BatchExtraction, BatchResult, BriefDraft, HiringOutlook, HiringRequest, Insight,
    MarketBrief, MarketMetrics, Posting, Recommendations, RequestAssessment, RunNotes, SalaryBand, SearchPlan,
    SearchPlanDraft,
)
from .state import BatchState, ScoutState

PREFS_NAMESPACE = "scout_prefs"  # long-term memory namespace in the LangGraph Store


def _user_id() -> str:
    return (get_config().get("configurable") or {}).get("user_id", "default")


def _store():
    try:
        return get_store()
    except Exception:  # graph compiled without a store
        return None


_CURRENCY_WORDS = {
    "INR": ("inr", "rupee", "₹", "lakh", "lpa"),
    "USD": ("usd", "dollar", "$"),
    "EUR": ("eur", "euro", "€"),
    "GBP": ("gbp", "pound", "£"),
}


def _stated_currency(code, user_text):
    """Keep the model's currency only if it is a real ISO code the user actually mentioned."""
    if not code or not code.strip().isalpha() or len(code.strip()) != 3:
        return None
    code = code.strip().upper()
    text = user_text.lower()
    words = _CURRENCY_WORDS.get(code, (code.lower(),))
    return code if any(w in text for w in words) else None


class ScoutNodes:
    def __init__(self, llm: LLM, search_tool, settings: Settings):
        self.llm = llm
        self.search_tool = search_tool
        self.s = settings

    # ------------------------------------------------------------------ 1. intake
    def intake(self, state: ScoutState) -> dict:
        """Store the raw request and reset counters. Loads remembered preferences (long-term memory)."""
        prefs = {}
        store = _store()
        if store is not None:
            item = store.get((PREFS_NAMESPACE, _user_id()), "prefs")
            prefs = item.value if item else {}
        return {
            "raw_request": state["raw_request"].strip(),
            "user_prefs": prefs,
            "clarify_rounds": 0,
            "fetch_attempt": 0,
            "postings": [],
        }

    # ------------------------------------------------------------------ 2. clarify or skip
    def assess_request(self, state: ScoutState) -> dict:
        """LLM parses the request (plus any answers so far) and decides if it is clear enough to search."""
        rounds = state.get("clarify_rounds", 0)
        parts = [f"Hiring request: {state['raw_request']}"]
        if state.get("clarifications"):
            parts.append("Clarifications so far:\n" + "\n".join(
                f"Q: {qa.question}\nA: {qa.answer}" for qa in state["clarifications"]))
        if state.get("user_prefs"):
            parts.append(f"Remembered preferences of this user from earlier runs: {json.dumps(state['user_prefs'])}")
        result: RequestAssessment = self.llm.structured(RequestAssessment).invoke(
            [SystemMessage(prompts.ASSESS_SYSTEM), HumanMessage("\n\n".join(parts))]
        )

        req = result.request
        user_text = state["raw_request"] + " " + " ".join(qa.answer for qa in state.get("clarifications", []))
        req.currency = _stated_currency(req.currency, user_text)
        questions = [q.strip() for q in result.questions if q.strip()][:3]
        is_clear = result.is_clear and bool(req.role.strip()) and bool(req.location.strip())
        if not is_clear and not questions:  # model said unclear but gave nothing to ask
            if not req.role.strip():
                questions.append("Which role do you want to hire for?")
            if not req.location.strip():
                questions.append("Which city or region should I look at?")
        if req.currency is None and state.get("user_prefs", {}).get("currency"):
            req.currency = state["user_prefs"]["currency"]

        update: dict[str, Any] = {"request": req}
        if is_clear or not questions or rounds >= self.s.max_clarify_rounds:
            # Proceed. If we are out of clarification rounds, record what is still unclear.
            assumptions = [a for a in result.assumptions
                           if req.currency or "currency" not in a.lower()]
            if not is_clear:
                assumptions.append(
                    f"Proceeded after {rounds} clarification round(s) although still unclear: "
                    + ("; ".join(result.ambiguities) or "request was vague"))
            if not req.role.strip() or not req.location.strip():
                update["warnings"] = ["Role or location still missing after clarification; results may be off-target."]
                req.role = req.role or state["raw_request"]
            update.update(is_clear=True, pending_questions=[], assumptions=assumptions)
        else:
            update.update(is_clear=False, pending_questions=questions)
        return update

    def clarify(self, state: ScoutState) -> dict:
        """HUMAN-IN-THE-LOOP pause. interrupt() saves the state via the checkpointer and stops the run.

        The caller resumes with Command(resume=answers); the node then re-runs from the top and
        interrupt() returns those answers instead of pausing."""
        questions = state["pending_questions"]
        answers = interrupt({
            "type": "clarify",
            "questions": questions,
            "understood_so_far": state["request"].model_dump(exclude_none=True),
        })
        return {
            "clarifications": _pair_answers(questions, answers),
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "pending_questions": [],
        }

    # ------------------------------------------------------------------ 3. plan & fetch
    def plan_search(self, state: ScoutState) -> dict:
        req = state["request"]
        draft: SearchPlanDraft = self.llm.structured(SearchPlanDraft).invoke([
            SystemMessage(prompts.PLAN_SYSTEM),
            HumanMessage(f"Request: {req.model_dump_json(exclude_none=True)}\n"
                         f"Assumptions: {state.get('assumptions', [])}"),
        ])
        warnings = []
        country = draft.country.strip().lower()
        if country not in ADZUNA_COUNTRIES:
            warnings.append(f"Country '{draft.country}' is not covered by the jobs API; searched the US instead.")
            country = "us"
        titles = list(dict.fromkeys(t.strip().lower() for t in draft.title_variants if t.strip()))[:4]
        plan = SearchPlan(
            title_variants=titles or [req.role.lower()], where=draft.where.strip(), country=country,
            max_days_old=draft.max_days_old, rationale=draft.rationale, target_postings=self.s.target_postings,
        )
        out: dict[str, Any] = {"plan": plan}
        if warnings:
            out["warnings"] = warnings
        return out

    def review_plan(self, state: ScoutState) -> dict:
        """Optional second pause: the user approves or edits the plan before any API call.
        Off unless the run is started with configurable.review_plan = True."""
        if not (get_config().get("configurable") or {}).get("review_plan"):
            return {}
        plan = state["plan"]
        decision = interrupt({"type": "review_plan", "plan": plan.model_dump(
            include={"title_variants", "where", "country", "max_days_old"})})
        if isinstance(decision, dict) and decision:
            allowed = {k: v for k, v in decision.items() if k in {"title_variants", "where", "country", "max_days_old"}}
            plan = plan.model_copy(update=allowed)
            if plan.country not in ADZUNA_COUNTRIES:
                plan = plan.model_copy(update={"country": state["plan"].country})
            answer = f"edited: {json.dumps(allowed)}"
        else:
            answer = "approved"
        return {"plan": plan, "clarifications": [QA(question="Approve the search plan?", answer=answer)]}

    def fetch_agent(self, state: ScoutState) -> dict:
        """The model, with search_jobs bound as a tool, decides which searches and pages to run."""
        msgs = state.get("fetch_messages", [])
        used = sum(len(m.tool_calls) for m in msgs if isinstance(m, AIMessage))
        budget = self.s.max_tool_calls_per_round
        if used >= budget:
            return {}  # budget spent: the router sends us on to collect_postings
        new: list = []
        if not msgs:
            plan = state["plan"]
            new = [
                SystemMessage(prompts.FETCH_SYSTEM.format(
                    plan=plan.model_dump_json(include={"title_variants", "where", "country", "max_days_old",
                                                       "distance_km"}),
                    target=plan.target_postings, budget=budget,
                    distance=", distance_km" if plan.distance_km else "",
                )),
                HumanMessage("Start fetching postings."),
            ]
        response: AIMessage = self.llm.with_tools([self.search_tool]).invoke(msgs + new)
        if response.tool_calls and used + len(response.tool_calls) > budget:
            # Keep the run bounded: execute only what fits in the budget, then stop.
            response = AIMessage(content=response.content, tool_calls=response.tool_calls[: budget - used],
                                 id=response.id)
        return {"fetch_messages": new + [response]}

    def collect_postings(self, state: ScoutState) -> dict:
        """Read the postings out of this round's tool results, merge with earlier rounds, dedupe."""
        found: list[Posting] = []
        warnings: list[str] = []
        total = state.get("total_available")
        for m in state.get("fetch_messages", []):
            if not isinstance(m, ToolMessage):
                continue
            art = m.artifact if isinstance(m.artifact, dict) else {}
            if art.get("error") or (m.status == "error"):
                warnings.append(f"Jobs API call failed: {art.get('error') or m.content}"[:300])
            found += [Posting.model_validate(p) for p in art.get("postings", [])]
            if art.get("total") is not None and total is None:
                total = art["total"]  # first successful call's count = the main search
        postings = dedupe(state.get("postings", []) + found)
        relevant = sum(title_matches(p.title, state["plan"].title_variants) for p in postings)
        if not any(isinstance(m, ToolMessage) for m in state.get("fetch_messages", [])):
            warnings.append("The model made no search calls in this round.")
        out: dict[str, Any] = {"postings": postings, "relevant_count": relevant, "total_available": total}
        if warnings:
            out["warnings"] = warnings
        return out

    def broaden_search(self, state: ScoutState) -> dict:
        """Too few postings: widen the date range and radius, simplify titles, and clear the round's messages."""
        attempt = state.get("fetch_attempt", 0) + 1
        plan = state["plan"]
        days = 60 if attempt == 1 else 90
        radius = 50 if attempt == 1 else 150
        simpler = [_strip_modifiers(t) for t in plan.title_variants]
        titles = list(dict.fromkeys(plan.title_variants + [t for t in simpler if t]))[:5]
        new_plan = plan.model_copy(update={
            "title_variants": titles, "max_days_old": max(plan.max_days_old, days),
            "distance_km": radius if plan.where else None, "attempt": attempt,
        })
        note = (f"Retry {attempt}: only {state.get('relevant_count', 0)} relevant postings, so the search was "
                f"broadened to the last {new_plan.max_days_old} days"
                + (f", within {radius} km of {plan.where}" if plan.where else "")
                + f", titles {titles}.")
        return {
            "plan": new_plan, "fetch_attempt": attempt, "assumptions": [note],
            "fetch_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],  # fresh tool-calling chat for this round
        }

    # ------------------------------------------------------------------ 4. analyse
    def analyse_batch(self, state: BatchState) -> dict:
        """One parallel worker: the LLM marks relevance and extracts skills for up to batch_size postings."""
        req = state["request"]
        ids = [p.id for p in state["postings"]]
        lines = [
            json.dumps({"id": p.id, "title": p.title, "company": p.company, "description": p.description[:700]},
                       ensure_ascii=False)
            for p in state["postings"]
        ]
        try:
            out: BatchExtraction = self.llm.structured(BatchExtraction).invoke([
                SystemMessage(prompts.ANALYSE_SYSTEM.format(role=req.role, location=req.location)),
                HumanMessage("Postings, one JSON object per line:\n" + "\n".join(lines)),
            ])
            known = set(ids)
            analyses = {a.posting_id: a for a in out.items if a.posting_id in known}  # drop invented ids
            result = BatchResult(batch_id=state["batch_id"], posting_ids=ids, analyses=list(analyses.values()))
        except Exception as exc:  # one bad batch must not sink the run
            result = BatchResult(batch_id=state["batch_id"], posting_ids=ids,
                                 error=f"{type(exc).__name__}: {str(exc)[:200]}")
        return {"batch_results": [result]}

    def aggregate(self, state: ScoutState) -> dict:
        """Merge all batch results and compute every number with code."""
        plan = state["plan"]
        metrics, _ = compute_metrics(
            state.get("postings", []), state.get("batch_results", []), plan.title_variants, plan.country,
            total_available=state.get("total_available"),
        )
        warnings = []
        failed = [b for b in state.get("batch_results", []) if b.error]
        if failed:
            warnings.append(f"{len(failed)} analysis batch(es) failed; their postings were kept by title match "
                            f"but contribute no skills data.")
        missing = sum(len(b.posting_ids) - len(b.analyses) for b in state.get("batch_results", []) if not b.error)
        if missing:
            warnings.append(f"The model skipped {missing} postings in its analysis; they count only by title match.")
        if metrics.relevant < self.s.min_postings:
            warnings.append(
                f"Only {metrics.relevant} relevant postings (target {self.s.min_postings}) after "
                f"{state.get('fetch_attempt', 0)} broadened retries; treat findings as directional.")
        if metrics.pay and metrics.relevant and metrics.pay.disclosure_share < 0.3:
            warnings.append(f"Only {round(metrics.pay.disclosure_share * 100)}% of postings disclose pay; "
                            "the salary band may not represent the whole market.")
        return {"metrics": metrics, "warnings": warnings}

    # ------------------------------------------------------------------ 5. write the brief
    def write_brief(self, state: ScoutState) -> dict:
        metrics: MarketMetrics = state["metrics"]
        req = state["request"]
        warnings = list(dict.fromkeys(state.get("warnings", [])))
        notes = RunNotes(
            questions_asked=state.get("clarifications", []), search_plan=state["plan"],
            fetch_retries_used=state.get("fetch_attempt", 0), postings_fetched=metrics.fetched_unique,
            postings_relevant=metrics.relevant, postings_analysed=metrics.analysed,
            assumptions=list(dict.fromkeys(state.get("assumptions", []) + [
                "Pay is shown in the local currency of the searched country, per year; hourly x2080, "
                "daily x260, monthly x12. Adzuna-estimated salaries are excluded.",
                "Hiring outlook is judged from demand signals (postings) only; the jobs API has no candidate supply data.",
            ])),
            warnings=warnings, model=self.llm.describe(),
        )
        if req.currency and metrics.pay and req.currency.upper() != metrics.pay.currency:
            notes.warnings.append(f"You asked for {req.currency}; pay is shown in {metrics.pay.currency} "
                                  "because no exchange-rate conversion is done.")

        brief = (self._empty_brief(req, metrics, notes) if metrics.relevant == 0
                 else self._llm_brief(req, metrics, notes, state["plan"]))
        self._remember_prefs(req)
        return {"brief": brief, "brief_markdown": render_markdown(brief)}

    def _llm_brief(self, req: HiringRequest, metrics: MarketMetrics, notes: RunNotes, plan: SearchPlan) -> MarketBrief:
        facts = {f.id: f for f in metrics.facts}
        draft: BriefDraft = self.llm.structured(BriefDraft).invoke([
            SystemMessage(prompts.BRIEF_SYSTEM),
            HumanMessage(
                f"Request: {req.model_dump_json(exclude_none=True)}\n"
                f"Searched: titles {plan.title_variants}, where '{plan.where}', country {plan.country}, "
                f"last {plan.max_days_old} days\n\nFACTS:\n"
                + "\n".join(f"[{f.id}] ({f.n_postings} postings) {f.text}" for f in metrics.facts)
                + "\n\nWARNINGS:\n" + ("\n".join(notes.warnings) or "none")
            ),
        ])

        # Confidence and posting counts are set by code from the cited facts, never by the model.
        disclosure = metrics.pay.disclosure_share if metrics.pay else None
        insights = []
        for d in draft.insights:
            cited = [facts[i] for i in d.fact_ids if i in facts]
            if not cited:
                notes.warnings.append(f"Dropped an insight that cited no known fact: {d.statement[:80]}")
                continue
            weakest = min(cited, key=lambda f: f.n_postings)  # a claim is only as strong as its thinnest evidence
            kind = "pay" if any(f.kind == "pay" for f in cited) else weakest.kind
            insights.append(Insight(
                statement=d.statement, fact_ids=[f.id for f in cited], posting_count=weakest.n_postings,
                confidence=confidence_for(weakest.n_postings, kind, disclosure),
            ))

        # Lead skills must be skills we actually counted; top up from the counts if needed.
        counted = [s for s, _ in metrics.top_skills]
        lookup = {s.lower(): s for s in counted}
        lead = [lookup[s.lower()] for s in draft.lead_skills if s.lower() in lookup]
        lead = list(dict.fromkeys(lead + counted))[: max(3, min(6, len(draft.lead_skills)))]

        band, salary_note = None, ""
        pay = metrics.pay
        if pay and pay.median is not None and pay.n_disclosed >= 5:
            band = SalaryBand(currency=pay.currency, low=pay.p25, median=pay.median, high=pay.p75,
                              based_on_postings=pay.n_disclosed)
            salary_note = (f"Middle 50% of disclosed pay: {_money(pay.p25, pay.currency)} to "
                           f"{_money(pay.p75, pay.currency)} a year ({confidence_for(pay.n_disclosed, 'pay', disclosure)} "
                           f"confidence, {pay.n_disclosed} postings).")
        else:
            salary_note = (f"Not enough disclosed salaries to recommend a band "
                           f"({pay.n_disclosed if pay else 0} postings disclose pay; at least 5 needed).")

        return MarketBrief(
            request=req, summary=draft.summary, insights=insights,
            recommendations=Recommendations(job_title=draft.suggested_title, salary_band=band,
                                            salary_note=salary_note, lead_skills=lead),
            hiring_outlook=HiringOutlook(label=draft.outlook, reason=draft.outlook_reason),
            run_notes=notes, metrics=metrics,
        )

    def _empty_brief(self, req: HiringRequest, metrics: MarketMetrics, notes: RunNotes) -> MarketBrief:
        """No relevant postings at all: say so plainly instead of asking the LLM to write about nothing."""
        return MarketBrief(
            request=req,
            summary=(f"No relevant postings for {req.role} in {req.location} were found, even after "
                     f"{notes.fetch_retries_used} broadened searches. There is not enough evidence for a market brief."),
            insights=[Insight(statement="No relevant postings were found in the searched period and area.",
                              confidence="Low", posting_count=0, fact_ids=["D1"])],
            recommendations=Recommendations(job_title=req.role, lead_skills=[],
                                            salary_note="No salary data: no relevant postings."),
            hiring_outlook=HiringOutlook(label="Hard to fill",
                                         reason="No matching postings found; the role may be rare here, or it is "
                                                "advertised under titles we did not search."),
            run_notes=notes, metrics=metrics,
        )

    def _remember_prefs(self, req: HiringRequest) -> None:
        """Long-term memory: keep the user's stated currency / work mode / seniority for next time."""
        store = _store()
        if store is None:
            return
        ns = (PREFS_NAMESPACE, _user_id())
        current = (store.get(ns, "prefs").value if store.get(ns, "prefs") else {}) or {}
        updates = {k: v for k, v in {"currency": req.currency, "work_mode": req.work_mode}.items() if v}
        if updates:
            store.put(ns, "prefs", {**current, **updates})


# ------------------------------------------------------------------ routers (conditional edges)
def route_after_assess(state: ScoutState) -> str:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_fetch_agent(state: ScoutState) -> str:
    """Run the tool calls the model asked for; when it stops asking, collect the results."""
    msgs = state.get("fetch_messages", [])
    last = msgs[-1] if msgs else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "collect_postings"


def make_route_after_collect(settings: Settings):
    def route_after_collect(state: ScoutState):
        """Decision 2: enough relevant postings? If not, broaden and fetch again (max 2 retries).
        Otherwise fan out one analyse_batch per chunk of postings, in parallel, with the Send API."""
        if state.get("relevant_count", 0) < settings.min_postings and \
                state.get("fetch_attempt", 0) < settings.max_fetch_retries:
            return "broaden_search"
        postings = state.get("postings", [])
        if not postings:
            return "aggregate"
        size = settings.batch_size
        return [
            Send("analyse_batch", {"batch_id": i // size, "postings": postings[i:i + size], "request": state["request"]})
            for i in range(0, len(postings), size)
        ]
    return route_after_collect


# ------------------------------------------------------------------ helpers
def dedupe(postings: list[Posting]) -> list[Posting]:
    """Same Adzuna id, or same title + company + location + opening of the description = one posting.

    The description is part of the key so that one employer hiring several people for the same title
    in one city is not collapsed into a single posting; reposts of one ad usually share their text."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
        key = (norm(p.title), p.company.lower(), p.location.lower(), norm(p.description)[:120])
        if p.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        out.append(p)
    return out


_MODIFIERS = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|entry[- ]level|remote|hybrid|"
                        r"i{1,3}|associate)\b", re.I)


def _strip_modifiers(title: str) -> str:
    return re.sub(r"\s+", " ", _MODIFIERS.sub("", title)).strip()


def _pair_answers(questions: list[str], answers: Any) -> list[QA]:
    """Accept answers as a list (in order), a dict (question or index -> answer) or one string."""
    def clean(a: Any) -> str:
        text = str(a).strip() if a is not None else ""
        return text or "(no answer)"

    if isinstance(answers, dict):
        return [QA(question=q, answer=clean(answers.get(q, answers.get(str(i), answers.get(i)))))
                for i, q in enumerate(questions)]
    if isinstance(answers, (list, tuple)):
        padded = list(answers) + [None] * (len(questions) - len(answers))
        return [QA(question=q, answer=clean(a)) for q, a in zip(questions, padded)]
    if len(questions) == 1:
        return [QA(question=questions[0], answer=clean(answers))]
    return [QA(question=" / ".join(questions), answer=clean(answers))]
