"""Load an approved workbook snapshot into DuckDB as one transaction."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
from pathlib import Path
from uuid import UUID, uuid4

import duckdb
import pandas as pd

from ledgerflow.db import initialize_schema, open_database
from ledgerflow.ingestion.normalize import Record, prepare_workbook
from ledgerflow.ingestion.validation import ValidatedWorkbook, validate_workbook


TABLE_ORDER = (
    "raw_workbook", "raw_worksheet", "raw_source_row", "dim_location", "dim_location_alias",
    "dim_platform_outlet", "dim_vendor", "dim_account", "fact_daily_sale", "fact_catering_invoice",
    "fact_aggregator_payout", "fact_purchase_invoice", "fact_petty_cash", "fact_cash_upi_variance",
    "fact_bank_transaction", "recon_bank_allocation", "control_reported_metric", "audit_data_issue",
)


@dataclass(frozen=True)
class ImportResult:
    status: str
    workbook_id: UUID
    sha256: str
    table_counts: dict[str, int]


def _existing_workbook(connection: duckdb.DuckDBPyConnection, digest: str) -> UUID | None:
    match = connection.execute("SELECT workbook_id FROM ledgerflow.raw_workbook WHERE sha256 = ?", [digest]).fetchone()
    return match[0] if match else None


def workbook_counts(connection: duckdb.DuckDBPyConnection, workbook_id: UUID) -> dict[str, int]:
    return {table: connection.execute(f"SELECT count(*) FROM ledgerflow.{table} WHERE workbook_id = ?", [workbook_id]).fetchone()[0]
            for table in TABLE_ORDER}


def _quoted(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _insert_batch(connection: duckdb.DuckDBPyConnection, table: str, records: list[Record]) -> None:
    if not records:
        return
    columns = tuple(records[0])
    field_set = set(columns)
    if any(record.keys() != field_set for record in records):
        raise ValueError(f"Inconsistent staged columns for {table}.")
    # Keep nullable integers distinct and let the schema size each fixed-point column.
    batch = pd.DataFrame(records, columns=columns, dtype=object)
    for column in columns:
        if any(isinstance(item, Decimal) for item in batch[column]):
            batch[column] = batch[column].map(lambda item: format(item, "f") if isinstance(item, Decimal) else item)
    staging_name = f"_ledgerflow_{uuid4().hex}"
    quoted_columns = ", ".join(_quoted(column) for column in columns)
    connection.register(staging_name, batch)
    connection.execute(f"INSERT INTO ledgerflow.{table} ({quoted_columns}) SELECT {quoted_columns} FROM {staging_name}")
    # On failure the transaction rollback removes the staged view with the inserts.
    connection.unregister(staging_name)


def persist_workbook(connection: duckdb.DuckDBPyConnection, validated: ValidatedWorkbook) -> ImportResult:
    """Insert an entire validated snapshot or return the already committed one."""
    book = validated.prepared
    existing = _existing_workbook(connection, book.digest)
    if existing is not None:
        return ImportResult("already_imported", existing, book.digest, workbook_counts(connection, existing))
    if book.tables.keys() - set(TABLE_ORDER):
        raise ValueError("Prepared workbook contains an unrecognized destination table.")
    connection.execute("BEGIN TRANSACTION")
    try:
        for table in TABLE_ORDER:
            _insert_batch(connection, table, validated.rows(table))
        inserted = workbook_counts(connection, book.workbook_id)
        if any(count != len(validated.rows(table)) for table, count in inserted.items()):
            raise ValueError("Database row counts differ from the validated snapshot.")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        existing = _existing_workbook(connection, book.digest)
        if existing is not None:
            return ImportResult("already_imported", existing, book.digest, workbook_counts(connection, existing))
        raise
    return ImportResult("imported", book.workbook_id, book.digest, inserted)


def ingest_workbook(workbook_path: Path, database_path: Path, *, currency_code: str = "INR") -> ImportResult:
    if workbook_path.resolve() == database_path.resolve() or database_path.suffix.lower() != ".duckdb":
        raise ValueError("Specify a separate .duckdb destination path.")
    if database_path.exists() and workbook_path.samefile(database_path):
        raise ValueError("The destination resolves to the same file as the workbook.")
    validated = validate_workbook(prepare_workbook(workbook_path, currency_code=currency_code))
    with open_database(database_path) as connection:
        initialize_schema(connection)
        return persist_workbook(connection, validated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    try:
        result = ingest_workbook(args.workbook, args.database)
    except duckdb.Error as error:
        parser.exit(1, f"DuckDB ingestion failed ({type(error).__name__}). No partial import was committed.\n")
    print(json.dumps(asdict(result), default=str, indent=2))


if __name__ == "__main__":
    main()
