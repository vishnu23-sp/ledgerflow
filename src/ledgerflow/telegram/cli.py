"""Launch LedgerFlow's authorized private Telegram bot."""

import argparse
import asyncio
import logging
import os
from pathlib import Path
import sqlite3
import sys

from pydantic import ValidationError
from telegram.error import TelegramError

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.telegram.config import TelegramSettings
from ledgerflow.telegram.handlers import TelegramHandlers
from ledgerflow.telegram.sessions import TelegramSessions
from ledgerflow.telegram.transport import (
    ActiveWebhookError, ApiCalls, build_polling_app, check_polling, configure_logging, error_category, run_polling,
)
from ledgerflow.telegram.voice import GroqTranscriber


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/processed/ledgerflow.duckdb"))
    parser.add_argument("--workbook", type=Path, default=Path("data/raw/restaurant_financial_data.xlsx"))
    parser.add_argument("--memory-db", type=Path, default=Path("outputs/ledgerflow-memory.sqlite3"))
    parser.add_argument("--check", action="store_true", help="Authenticate and check for an active webhook.")
    args = parser.parse_args()
    os.environ.setdefault("PTB_TIMEDELTA", "true")
    configure_logging()
    try:
        config = TelegramSettings()
        app = build_polling_app(config)
        if args.check:
            async def probe() -> None:
                try:
                    await ApiCalls(config).run(app.initialize, replay_safe=True, stage="get_me")
                    await check_polling(app, config)
                    print(f"Telegram authenticated @{app.bot.username}. Long polling is available.")
                finally:
                    await app.shutdown()

            asyncio.run(probe())
            return 0
        for source in (args.database, args.workbook):
            if args.memory_db.resolve() == source.resolve() or (
                args.memory_db.exists() and source.exists() and args.memory_db.samefile(source)
            ):
                parser.error("Conversation storage must be separate from either financial input.")
        planner = GroqPlanner(LLMSettings())
        with planner.client:
            args.memory_db.parent.mkdir(parents=True, exist_ok=True)
            storage = TelegramSessions(args.memory_db)
            agent = FinancialAgent(planner, ToolRegistry(args.database, args.workbook), memory=storage)
            TelegramHandlers(config, agent, storage, GroqTranscriber(planner, config.transcription_model)).install(app)
            logging.getLogger(__name__).info(
                "Telegram runtime pid=%s Python=%s financial_model=%s transcription_model=%s authorized_users=%s",
                os.getpid(), sys.version.split()[0], planner.settings.model, config.transcription_model,
                len(config.allowed_user_ids),
            )
            run_polling(app, config)
        return 0
    except ValidationError:
        print("Telegram or Groq configuration is missing or invalid. See .env.example.")
    except (TelegramError, ActiveWebhookError) as error:
        print(f"Telegram stopped ({error_category(error)}).")
    except (sqlite3.Error, OSError):
        print("Telegram conversation storage or runtime resources are unavailable.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
