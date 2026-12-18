"""Interactive terminal interface for the approved financial agent workflow."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import sys
from uuid import UUID

from pydantic import ValidationError

from ledgerflow.agents.answer import render_answer
from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.memory import ConversationAccessError, ConversationStore, Session
from ledgerflow.agents.tools import ToolRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask LedgerFlow a read-only financial question.")
    parser.add_argument("--database", type=Path, default=Path("data/processed/ledgerflow.duckdb"))
    parser.add_argument("--workbook", type=Path, default=Path("data/raw/restaurant_financial_data.xlsx"))
    parser.add_argument("--question", help="Run a single question and exit.")
    parser.add_argument("--metrics", action="store_true", help="Print provider and tool usage for each request.")
    parser.add_argument("--memory-db", type=Path, default=Path("outputs/ledgerflow-memory.sqlite3"))
    parser.add_argument("--history-limit", type=int, default=12, help="Number of completed turns kept per session.")
    sessions = parser.add_mutually_exclusive_group()
    sessions.add_argument("--new-session", type=Path, metavar="FILE", help="Create a local session credential file.")
    sessions.add_argument("--session-file", type=Path, help="Resume a session from its credential file.")
    operations = parser.add_mutually_exclusive_group()
    operations.add_argument("--history", action="store_true", help="Show structured history for the selected session.")
    operations.add_argument("--reset", action="store_true", help="Clear the selected session's conversation context.")
    args = parser.parse_args()
    if (args.history or args.reset) and not args.session_file:
        parser.error("--history and --reset require --session-file")
    store, session = None, None
    try:
        if args.new_session or args.session_file:
            if args.memory_db.resolve() in {args.database.resolve(), args.workbook.resolve()}:
                parser.error("Conversation memory requires a separate SQLite file.")
            store = ConversationStore(args.memory_db, history_limit=args.history_limit)
        if args.new_session:
            with os.fdopen(os.open(args.new_session, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
                           "w", encoding="utf-8") as file:
                session = store.create()
                json.dump({"owner_id": str(session.owner_id), "conversation_id": str(session.conversation_id)}, file)
            print(f"Created conversation {session.conversation_id}.")
            return 0
        if args.session_file:
            identity = json.loads(args.session_file.read_text(encoding="utf-8"))
            session = Session(UUID(identity["owner_id"]), UUID(identity["conversation_id"]))
            if args.reset:
                store.reset(session)
                print("Conversation history cleared.")
                return 0
            if args.history:
                for record in store.history(session):
                    tools = ", ".join(call.tool for call in record.calls)
                    print(f"{record.intent} · {record.status}" + (f" · {tools}" if tools else ""))
                return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error, ConversationAccessError):
        print("Conversation storage or credentials are unavailable. Check the selected files.")
        return 2
    try:
        settings = LLMSettings()
    except ValidationError:
        print("Groq configuration is missing or invalid. See .env.example.")
        return 2
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    planner = GroqPlanner(settings)
    with planner.client:
        agent = FinancialAgent(planner, ToolRegistry(args.database, args.workbook), memory=store)

        def display(question: str) -> int:
            turn = agent.ask(question, session=session)
            print(render_answer(turn.answer))
            if args.metrics:
                print(json.dumps(asdict(turn.metrics)))
            return int(turn.answer.status == "error")

        if args.question is not None:
            return display(args.question)
        print("LedgerFlow financial Q&A. Enter 'exit' to leave.")
        while True:
            try:
                question = input("\nQuestion> ")
            except (EOFError, KeyboardInterrupt):
                return 0
            if question.strip().casefold() in {"exit", "quit"}:
                return 0
            if question.strip():
                display(question)


if __name__ == "__main__":
    raise SystemExit(main())
