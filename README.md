# LedgerFlow

LedgerFlow is a conversational financial intelligence system for restaurant owners. A Groq model interprets questions, LangGraph orchestrates typed financial tools, and deterministic Python and read-only DuckDB queries calculate the answers. Telegram supports authorized private text and English voice requests, evidence, conversation history and dynamic financial documents.

## Run locally

Install Python 3.12 and uv, then run `uv sync` in the project directory. Configure `.env` using `.env.example`, including `GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ALLOWED_USER_IDS`. Keep the credentials private. The supplied workbook and prepared financial database are expected at `data/raw/restaurant_financial_data.xlsx` and `data/processed/ledgerflow.duckdb`.

Start the Telegram bot with one polling process.

```powershell
uv run python -m ledgerflow.telegram.cli
```

Run the terminal agent with execution metrics.

```powershell
uv run python -m ledgerflow.agents.cli --metrics
```

The workbook covers September through November 2026. Relative reporting dates use 1 December 2026 as the dataset reference date. Financial scenario outcomes describe projections with explicit assumptions. Revenue represents sales after the applicable POS discounts and loyalty adjustments, before GST, and does not establish profitability.

## Verification

```powershell
uv run python -m ledgerflow.finance.verification data/raw/restaurant_financial_data.xlsx data/processed/ledgerflow.duckdb
uv run pytest -q
```

See the [project progress](docs/PROGRESS.md), [financial verification](docs/02-financial-engine/financial-calculation-verification.md) and [final production reliability](docs/05-advanced-features/final-production-reliability.md) for execution results, limitations and source traceability. The original workbook, database, credentials, local conversation state and generated reports are excluded from Git. Supply the authorized financial dataset separately for reproducibility. Instructions for building the verified database are in [database ingestion](docs/01-data-engineering/database-ingestion.md) and [data quality remediation](docs/01-data-engineering/data-quality-remediation.md).
