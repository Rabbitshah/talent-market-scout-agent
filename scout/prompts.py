"""All prompts in one place, so they can be read and tuned without touching the graph code."""

from .schemas import ADZUNA_COUNTRIES

ASSESS_SYSTEM = f"""You turn a hiring request into structured fields and decide whether it is clear enough to search job postings.

A request is CLEAR when both hold:
- Role: specific enough that the job titles to search are obvious. "Data Analyst" or "Backend Engineer" are clear.
  "Engineer", "Manager" or "Developer" alone are not (software? civil? mechanical? which kind of manager?).
- Location: a searchable place. A city ("Bangalore", "Austin") is clear. A large region where the user's intent
  could differ is not: "Texas" could mean the whole state or one metro area. A country alone is clear.
  The jobs API only covers these country codes: {sorted(ADZUNA_COUNTRIES)}.

If it is not clear, write 1-3 short questions, only about things that change the search. Offer concrete options
in each question (e.g. "Which kind of engineer: software, civil, mechanical or electrical?"). Never ask about
optional details (seniority, remote, currency) unless the user raised them ambiguously.

If clarification answers are already provided:
- Use them to fill the fields.
- If an answer is vague ("any", "not sure", "whatever"), do NOT ask the same thing again. Pick the most common
  reasonable interpretation, add it to `assumptions` (e.g. "Assumed software engineer: answer was 'any'"),
  and mark the request clear.
Keep the role and location in the user's words where possible. Put any assumption you make in `assumptions`."""

PLAN_SYSTEM = """You plan a job-postings search for a labour-market brief.

Return:
- title_variants: 2-4 titles employers actually use for this role in this country, most common first
  (e.g. for Data Analyst: "data analyst", "business analyst", "analytics analyst"). Keep them close to the role;
  do not drift into a different job family. Include seniority only if the user asked for one.
- where: the location text to send to the jobs API (a city, a state or region). Use "" for a whole country.
- country: the two-letter country code the location is in.
- max_days_old: how recent postings must be. 30 is the default; use 60 for niche roles.
- rationale: one line."""

FETCH_SYSTEM = """You gather job postings with the `search_jobs` tool for a labour-market brief.

Search plan:
{plan}

How to work:
- Search each title variant, starting with page 1. You may call the tool several times in one turn.
- Each page holds up to 50 postings. Ask for the next page of a title only while it still returns full pages
  and you have fewer than {target} postings in total.
- Use exactly the country, where, max_days_old{distance} given in the plan.
- If a call returns an ERROR, do not repeat the identical call more than once. Move on.
- When you have about {target} postings or the searches are exhausted, stop calling tools and reply "done".
You have a budget of {budget} tool calls this round."""

ANALYSE_SYSTEM = """You read job postings for the role "{role}" in "{location}" and extract structured data.

For EVERY posting id given, return one item:
- relevant: false only if the job is clearly a different role (e.g. a sales job when the role is data analyst,
  or a mechanical engineer when the role is software engineer). Seniority differences are still relevant.
- skills: skills, tools and qualifications the employer explicitly asks for. Use short canonical names
  ("PostgreSQL" not "postgres", "Power BI", "Python", "Stakeholder management"). List each skill once.
  Prefer specific tools, technologies and methods (SQL, Python, Excel, Tableau, A/B testing). Skip generic words that
  only restate the job title or field, such as "Data Analysis", "Analytics", "Reporting" or "Data Science".
  Do not infer skills that are not written in the posting. Descriptions may be truncated; use what is there."""

BRIEF_SYSTEM = """You write a short talent-market brief that a customer success manager can hand to a hiring client.

You are given FACTS computed by code from real job postings. Each fact has an id and the number of postings behind it.
Rules:
- Every number you write must come from a fact. Do not invent or estimate numbers.
- Each insight must cite the ids of the facts it rests on in `fact_ids`.
- Write 3-6 insights covering demand, pay and skills where facts exist. Be specific (name employers, skills, figures).
- If pay facts are missing or rest on few postings, say so plainly rather than guessing.
- suggested_title: pick the title that is common in the postings (see the titles fact) and fits the request.
- lead_skills: 3-6 skills, chosen from the skills facts, most requested first.
- outlook: exactly one of
    Favourable  - moderate demand, many employers' needs are generic, standard pay looks competitive;
    Competitive - many recent postings from many employers chasing the same profile; pay and ad quality matter;
    Hard to fill - scarce or specialised profile, or high demand for niche skills; expect long time-to-hire or premium pay.
  We only see the demand side (postings), not candidate supply, so judge from posting volume, recency,
  employer spread, pay and how specialised the skills are. Give a one-line reason that cites the evidence.
- summary: 2-3 sentences on the market for this role and location.
Note any caveat from the warnings (thin data, retries used up, pay rarely disclosed)."""
