# Talent Market Scout Agent

A human-in-the-loop agent built with LangGraph and LangChain. You give it a hiring request like
`"Data Analyst, Bangalore"` and it returns a talent-market brief: how many jobs are open, what they pay, which skills
employers ask for, and how hard the role will be to hire. Postings come live from the
[Adzuna jobs API](https://developer.adzuna.com/).

Example session (the model words the questions, so they vary):

```
$ python run.py "Engineer, Texas"
  ✓ intake
  ✓ assess_request
🤔 I need a bit more detail:
  1. Which kind of engineer: software, civil, mechanical or electrical?
     > software
  2. The whole of Texas, or one metro area such as Austin, Dallas or Houston?
     > Austin
  ✓ clarify  ✓ assess_request  ✓ plan_search  ✓ fetch_agent  ✓ tools ...  ✓ write_brief
# Talent market brief: Software Engineer in Austin, Texas
...
```

## How it works

1. **Intake.** The request goes into a typed graph state.
2. **Clarify.** The LLM decides whether the role and location are specific enough. If they aren't, the graph pauses
   with `interrupt()`, shows 1 to 3 questions, and resumes with `Command(resume=answers)` on the same thread. Vague
   answers like "any" don't cause endless questions: after 2 rounds it carries on and records its assumption.
3. **Plan and fetch.** The LLM drafts a search plan (title variants, location, country, date range). Then a
   tool-calling loop lets the model call the `search_jobs` tool and choose which titles and pages to fetch. Code
   deduplicates the postings. If fewer than 30 relevant ones come back, it broadens the search (longer date range,
   wider radius, simpler titles) and fetches again, at most twice. After that it carries on and says so.
4. **Analyse in batches.** Code splits the postings into batches of 50 and analyses them in parallel with LangGraph's
   `Send` API. The LLM marks relevance and pulls out skills. Code computes every number: volume, recency, top employers,
   the pay median and middle 50% (annualised, one currency), the share of postings that disclose pay, and skill
   counts (once per posting, with variants like "Postgres" and "PostgreSQL" merged).
5. **Brief.** The LLM writes the summary, insights, recommendations and hiring outlook through a Pydantic schema and
   cites the ids of the code-computed facts. Code then sets each insight's posting count and confidence tag from the
   facts it cites, fills the salary band from the computed percentiles, and drops any insight that cites nothing
   real. The output is JSON (`MarketBrief`) and Markdown.

The graph diagram is in [docs/graph.md](docs/graph.md), and [WRITEUP.md](WRITEUP.md) explains the design.

## Setup

Python 3.11 or newer.

```bash
git clone https://github.com/Rabbitshah/talent-market-scout-agent.git
cd talent-market-scout-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # then fill in the keys
```

`.env` needs:

| Variable | What it is |
|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free key from https://developer.adzuna.com/signup |
| `LLM_MODEL` | `provider:model`. The default is `anthropic:claude-sonnet-5-5`. `openai:...` and `google_genai:...` also work, but check the model name against the provider's current list. |
| `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` / `GOOGLE_API_KEY`) | The key for the provider in `LLM_MODEL` |
| `FALLBACK_LLM_MODEL` | Optional second model, used only when the first keeps returning malformed output |

## Running it

```bash
python run.py "Data Analyst, Bangalore"                          # clear request, goes straight through
python run.py "Engineer, Texas"                                  # ambiguous, so it pauses and asks you
python run.py "Engineer, Texas" --answers "Software" "Austin"    # same, with the answers given up front
python run.py "Data Analyst, Bangalore" --review-plan            # extra pause to approve or edit the search plan
python run.py "Data Analyst, Bangalore" --save samples/data-analyst-bangalore
python run.py "Data Analyst, Bangalore" --offline                # no keys: fake LLM and fake API, checks the wiring only
python run.py --draw                                             # print the graph as Mermaid
pytest -q                                                        # 22 offline tests, no keys needed
```

At the plan-review pause, press Enter to approve, or paste JSON such as
`{"title_variants": ["bi analyst"], "max_days_old": 60}`.

Long-term memory: currency and work-mode preferences you state are saved to a LangGraph `Store` (the SQLite file
`.scout_memory.db`) under `--user <id>` and reused on later runs. `--no-memory` turns it off.

## Project layout

```
scout/
  state.py     typed graph state (TypedDict plus reducers)
  schemas.py   Pydantic models: LLM output schemas and the MarketBrief
  graph.py     StateGraph wiring: nodes, edges, conditional edges, checkpointer
  nodes.py     node functions and the routing functions for the conditional edges
  tools.py     search_jobs as a LangChain @tool (content plus artifact)
  adzuna.py    Adzuna HTTP client: timeouts, retries, backoff on 429/5xx
  salary.py    salary normalisation (period detection, annualising, outliers)
  skills.py    skill-variant merging, counted once per posting
  metrics.py   all numbers, citable facts and confidence thresholds
  prompts.py   every prompt in one place
  render.py    MarketBrief to Markdown
run.py         CLI: handles the pauses, saves samples
tests/         fake LLM and fake jobs API, end-to-end and unit tests
samples/       two real runs (clear and ambiguous)
```

## Design decisions

- **Numbers from code, words from the model.** The LLM sees a list of facts, each with an id and the number of
  postings behind it, and has to cite them. Confidence tags come from those counts, so the model can't inflate them.
- **Confidence thresholds.** High means 50 or more postings behind the number, Medium is 15 to 49, Low is under 15.
  A claim takes the count of its weakest cited fact. Pay findings are capped at Medium when under 30% of postings
  disclose pay, because employers that publish pay aren't a random sample.
- **Salary.** Take the midpoint of min and max. Read the period from the text ("per hour", "LPA") if the number is
  plausible for it, otherwise from its size, using per-currency thresholds. Convert to annual (hourly x2080, daily
  x260, weekly x52, monthly x12). Skip Adzuna's predicted salaries, since the employer never disclosed them, and drop
  IQR outliers.
- **Tool output as artifact.** The model sees a one-line summary per search (count, top titles) instead of 50
  descriptions, which keeps the fetch loop cheap. The full postings ride along as the tool message's artifact.
- **Bounded cost.** At most 10 tool calls per fetch round, 250 target postings, and 2 broadened retries.

## Known limitations

- **Demand side only.** Adzuna gives postings, not candidate supply, so the hiring outlook is a judgement from
  posting volume, recency, employer spread, pay and skill specialisation. It is not a time-to-hire model.
- **Descriptions are snippets.** Adzuna returns only the start of each description, so skills mentioned later are
  missed and skill shares are probably understated.
- **Salary periods are guessed.** Unlabelled numbers are classified by size, and for INR a value under 1.5 lakh is
  read as monthly. Unusual pay structures can be misread. Pay disclosure is low in some markets (often India), so
  bands there rest on few postings.
- **No currency conversion.** Pay is shown in the searched country's currency. If you asked for a different one, the
  warnings say so.
- **Relevance is the model's call**, with a title-match fallback. Borderline titles can go either way.
- **Cross-board duplicates** are caught only when the title, employer, location and start of the description match.
- **Location coverage** is limited to Adzuna's countries.
- **Checkpoints live in memory.** A paused run resumes within the same process, not after a restart.
