# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState` (a `TypedDict`). Each node returns only the keys
it changes; lists that grow over time (`clarifications`, `assumptions`, `warnings`, `batch_results`) use an
`operator.add` reducer, and the tool-calling chat uses `add_messages`.

`intake → assess_request → (clarify ⟲) → plan_search → review_plan → fetch_agent ⇄ tools → collect_postings →
(broaden_search ⟲ | analyse_batch ×N) → aggregate → write_brief`

- **Two routing decisions live in the graph as conditional edges.** `route_after_assess` (clear? else clarify) and
  `route_after_collect` (enough relevant postings? else broaden, at most 2 retries). The second router also does the
  fan-out: it returns one `Send("analyse_batch", …)` per 50 postings, so batches run in parallel and `aggregate`
  waits for all of them.
- **The model drives the fetching.** `search_jobs` is a LangChain `@tool` bound to the model; a `ToolNode` executes
  the calls. The tool returns a short summary as content and the full postings as an artifact, so the model can
  decide on pages and titles without reading thousands of tokens of descriptions. A per-round budget caps calls.
- **Numbers are computed by code, not the LLM.** `aggregate` turns postings into metrics and a list of *facts*
  (id, sentence, postings behind it). The brief writer must cite fact ids; code then sets each insight's posting
  count (from its weakest cited fact) and confidence tag, fills the salary band, and drops uncited insights.
  This is why every number in the brief traces back to real postings.
- **Structured output everywhere.** Four Pydantic schemas (`RequestAssessment`, `SearchPlanDraft`,
  `BatchExtraction`, `BriefDraft`) via `with_structured_output`, with 3 retries on malformed output and an optional
  fallback model.

## Human-in-the-loop

`clarify` calls `interrupt({...questions...})`. The `MemorySaver` checkpointer saves the state and the run stops;
the CLI shows the questions and calls `graph.invoke(Command(resume=answers), config)` with the **same `thread_id`**.
LangGraph re-runs `clarify` from the top, `interrupt()` now returns the answers, they are added to
`clarifications`, and the graph goes back to `assess_request` with them. Vague answers are handled by the
assessment prompt (assume and record, don't re-ask) plus a hard cap of 2 rounds in code. A clear request skips the
pause entirely. An optional second pause (`--review-plan`) lets the user approve or edit the search plan before
any API call. A LangGraph `Store` (SQLite) remembers stated preferences (currency, work mode) across runs.

## Failure modes (honest)

- **Demand-only outlook.** The API has no candidate data, so "Hard to fill" vs "Competitive" is an informed
  judgement from postings, not a measurement. Two runs can label the same market differently.
- **Truncated descriptions** (Adzuna returns snippets) understate skill shares; a skill at 30% may really be higher.
- **Salary heuristics can misread pay periods** when postings don't label them, and low disclosure (common in India)
  makes bands thin; the brief caps confidence and warns, but the band is still only as good as the sample.
- **Relevance judgements are imperfect.** "Engineer" variants or adjacent titles (BI analyst vs data analyst) can be
  included or dropped inconsistently; Adzuna's own keyword matching also returns off-target jobs.
- **The model can under-use the tool** (e.g. fetch only page 1). The broaden loop recovers volume, but at the cost
  of mixing older or wider-radius postings, which the brief states in its run notes.
- **Cross-board duplicates** with different wording survive deduplication and slightly inflate counts.

## What's next

- A small web UI (Streamlit) that renders the pause as a form, and a deployed demo link.
- Fetch full descriptions for a sample of postings to correct skill shares; add currency conversion.
- A supply proxy (e.g. candidate-profile counts) so the outlook compares demand with supply.
- An evaluation set of requests with checked answers, to measure clarification precision and relevance accuracy.
- Persist checkpoints (SQLite/Postgres) so a paused run survives a restart, and add LangSmith tracing.
