# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState` (a `TypedDict`). Each node returns only the keys it
changes. Lists that grow during a run (`clarifications`, `assumptions`, `warnings`, `batch_results`) use an
`operator.add` reducer, and the tool-calling chat uses `add_messages`.

`intake → assess_request → (clarify ⟲) → plan_search → review_plan → fetch_agent ⇄ tools → collect_postings →
(broaden_search ⟲ | analyse_batch ×N) → aggregate → write_brief`

Two decisions are conditional edges. `route_after_assess` asks whether the request is clear, and if not it goes to
`clarify`. `route_after_collect` asks whether there are enough relevant postings, and if not it broadens the search,
at most twice. The second router also does the fan-out: it returns one `Send("analyse_batch", ...)` per 50 postings,
so batches run in parallel and `aggregate` waits for all of them.

The model decides what to fetch. `search_jobs` is a LangChain `@tool` bound to the model, and a `ToolNode` runs the
calls. The tool returns a short summary as its content and the full postings as an artifact, so the model can pick
titles and pages without reading thousands of tokens of descriptions. A per-round budget caps the number of calls.

The numbers come from code. `aggregate` turns postings into metrics and a list of facts (an id, a sentence, and the
number of postings behind it). The brief writer has to cite fact ids. Code then sets each insight's posting count
(taken from its weakest cited fact) and its confidence tag, fills in the salary band, and drops any insight that
cites nothing. Every figure in the brief traces back to real postings.

All four LLM calls (`RequestAssessment`, `SearchPlanDraft`, `BatchExtraction`, `BriefDraft`) return Pydantic models
through `with_structured_output`. The code retries malformed output 3 times, then sends the prompt to an optional
fallback model.

## Human-in-the-loop

`clarify` calls `interrupt()` with the questions. The `MemorySaver` checkpointer saves the state and the run stops.
The CLI shows the questions, then streams `Command(resume=answers)` into the graph with the same `thread_id`.
LangGraph re-runs `clarify` from the top, this time `interrupt()` returns the answers, they are added to
`clarifications`, and the graph goes back to `assess_request`.

Vague answers don't loop forever. The assessment prompt says to assume and record, and the code stops asking after
2 rounds. A clear request skips the pause. An optional second pause (`--review-plan`) lets the user approve or edit
the search plan before any API call. A LangGraph `Store` (SQLite) keeps stated preferences, such as currency, between
runs.

## Failure modes

- **The outlook is demand only.** Adzuna has no candidate data, so "Hard to fill" versus "Competitive" is a judgement
  from posting volume, recency, employer spread, pay and skills. Two runs can label the same market differently.
- **Descriptions are cut short.** Adzuna returns snippets, so skills mentioned late in an ad are missed. A skill
  shown at 30% may really be higher.
- **Pay periods can be misread.** When a posting doesn't say hourly or monthly, the code guesses from the size of
  the number. Low pay disclosure (common in India) leaves thin samples. The brief caps confidence and warns, but a
  band is only as good as its sample.
- **Relevance is imperfect.** Adjacent titles (BI analyst versus data analyst) can be kept or dropped inconsistently,
  and Adzuna's keyword matching returns some off-target jobs.
- **The model may under-use the tool**, for example by fetching only page 1. The broaden loop recovers volume, but it
  mixes in older or wider-radius postings. The run notes say so.
- **Cross-board duplicates** worded differently survive deduplication and slightly inflate counts.

## What's next

- A small web UI that shows the pause as a form, plus a deployed demo.
- Full descriptions for a sample of postings, to correct skill shares, and currency conversion.
- A supply signal, such as candidate-profile counts, so the outlook compares demand with supply.
- An evaluation set of requests with checked answers, to measure clarification and relevance accuracy.
- Persistent checkpoints so a paused run survives a restart, and tracing.
