"""Command-line runner for the Talent Market Scout Agent.

    python run.py "Data Analyst, Bangalore"
    python run.py "Engineer, Texas" --save samples/engineer-texas
    python run.py "Engineer, Texas" --answers "Software engineer" "Austin only"   # non-interactive
    python run.py "Data Analyst, Bangalore" --review-plan                       # second pause: approve the plan
    python run.py --draw                                                         # print the graph as Mermaid
    python run.py "Engineer, Texas" --offline                                    # no keys: fake LLM + fake API
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph

MEMORY_DB = ".scout_memory.db"  # long-term memory (LangGraph Store) lives here; git-ignored


def open_store(enabled: bool):
    """SQLite-backed LangGraph Store so preferences survive between runs."""
    if not enabled:
        return contextlib.nullcontext(None)
    from langgraph.store.sqlite import SqliteStore

    return SqliteStore.from_conn_string(MEMORY_DB)


def ask_user(payload: dict, scripted: list[str]) -> object:
    """Show the interrupt payload and collect the resume value."""
    if payload["type"] == "clarify":
        print("\n🤔 I need a bit more detail:")
        answers = []
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
            if scripted:
                a = scripted.pop(0)
                print(f"     > {a}")
            else:
                a = input("     > ")
            answers.append(a)
        return answers
    if payload["type"] == "review_plan":
        print("\n📝 Search plan:\n" + json.dumps(payload["plan"], indent=2))
        raw = scripted.pop(0) if scripted else input("Press Enter to approve, or paste JSON edits: ").strip()
        return json.loads(raw) if raw.startswith("{") else "approve"
    raise ValueError(f"Unknown pause type {payload['type']}")


def save_run(folder: Path, out: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    brief = out["brief"]
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2))
    (folder / "brief.md").write_text(out["brief_markdown"])
    qa = brief.run_notes.questions_asked
    lines = ["# Questions the agent asked", ""]
    lines += [f"{i}. **{x.question}**  \n   Answer: {x.answer}" for i, x in enumerate(qa, 1)] or ["None: the request was clear."]
    (folder / "questions.md").write_text("\n".join(lines) + "\n")
    print(f"\n💾 Saved brief.json, brief.md and questions.md to {folder}/")


def main() -> int:
    try:
        run(parse_args())
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except Exception as exc:  # show a short, readable error instead of a traceback
        print(f"\n❌ Run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("   Check your .env keys (see .env.example). Run with PYTHONDEVMODE=1 for details.", file=sys.stderr)
        if sys.flags.dev_mode:
            raise
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--answers", nargs="*", default=[], help="Scripted answers to the clarifying questions")
    ap.add_argument("--review-plan", action="store_true", help="Pause so you can approve or edit the search plan")
    ap.add_argument("--save", help="Folder to save brief.json / brief.md / questions.md")
    ap.add_argument("--user", default="default", help="User id for long-term memory")
    ap.add_argument("--no-memory", action="store_true", help="Do not read or write long-term memory")
    ap.add_argument("--draw", action="store_true", help="Print the graph as Mermaid and exit")
    ap.add_argument("--offline", action="store_true",
                    help="Use the test fakes instead of the real LLM and Adzuna (checks wiring; output is synthetic)")
    args = ap.parse_args()
    if not args.request and not args.draw:
        ap.error("give a hiring request, e.g. \"Data Analyst, Bangalore\"")
    return args


def run(args: argparse.Namespace) -> None:
    if args.draw:
        from scout.config import Settings
        from tests.fakes import FakeJobsClient, FakeLLM

        print(build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(), settings=Settings()).get_graph().draw_mermaid())
        return

    scripted = list(args.answers)
    with open_store(not args.no_memory) as store:
        if store is not None:
            store.setup()
        if args.offline:
            from tests.fakes import FakeJobsClient, FakeLLM

            graph = build_graph(llm=FakeLLM(), jobs_client=FakeJobsClient(), store=store)
        else:
            graph = build_graph(store=store)
        # thread_id ties all steps of one run together in the checkpointer, so a paused run resumes in place.
        config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": args.user,
                                   "review_plan": args.review_plan}}
        payload: object = {"raw_request": args.request}
        while True:
            paused = None
            for update in graph.stream(payload, config, stream_mode="updates"):
                for node, value in update.items():
                    if node == "__interrupt__":
                        paused = value[0].value
                    else:
                        print(f"  ✓ {node}")
            if paused is None:
                break
            payload = Command(resume=ask_user(paused, scripted))

        out = graph.get_state(config).values
        print("\n" + out["brief_markdown"])
        if args.save:
            save_run(Path(args.save), out)


if __name__ == "__main__":
    sys.exit(main())
