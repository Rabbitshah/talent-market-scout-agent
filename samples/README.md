# Sample runs

Two real runs, made with live Adzuna data and the configured LLM:

| Folder | Request | What it shows |
|---|---|---|
| `data-analyst-bangalore/` | "Data Analyst, Bangalore" | Clear request: no questions, straight through |
| `engineer-texas/` | "Engineer, Texas" | Ambiguous request: the clarifying pause, the answers, then the brief |

Each folder holds `brief.json` (the `MarketBrief`), `brief.md` (readable version) and `questions.md`
(questions asked and answers given).

To reproduce (needs keys in `.env`):

```bash
python run.py "Data Analyst, Bangalore" --save samples/data-analyst-bangalore
python run.py "Engineer, Texas" --save samples/engineer-texas
```

Results change day to day because postings are live.
