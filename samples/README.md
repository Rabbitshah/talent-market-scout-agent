# Sample runs

Two runs made with live Adzuna data and a real LLM:

| Folder | Request | What it shows |
|---|---|---|
| `data-analyst-bangalore/` | "Data Analyst, Bangalore" | A clear request. No questions, straight through. |
| `engineer-texas/` | "Engineer, Texas" | An ambiguous request. The pause, the answers, then the brief. |

Each folder has `brief.json` (the `MarketBrief`), `brief.md` (the readable version) and `questions.md` (the questions
asked and the answers given).

To reproduce them you need keys in `.env`:

```bash
python run.py "Data Analyst, Bangalore" --save samples/data-analyst-bangalore
python run.py "Engineer, Texas" --save samples/engineer-texas
```

Results shift from day to day because the postings are live.
