from datetime import date
from decimal import Decimal
from uuid import uuid4

import duckdb
import pytest

from ledgerflow.db import initialize_schema, open_database
from ledgerflow.ingestion.load import _insert_batch, ingest_workbook, persist_workbook, workbook_counts
from ledgerflow.ingestion.normalize import PreparedWorkbook
from ledgerflow.ingestion.validation import ValidatedWorkbook


def staged(digest="a" * 64, invalid_issue=False):
    book = PreparedWorkbook(uuid4(), digest, date(2026, 11, 30))
    source = uuid4()
    book.add("raw_workbook", file_name="synthetic.xlsx", sha256=digest, currency_code="INR", reporting_date=book.reporting_date)
    book.add("raw_worksheet", sheet_name="Purchase invoices", sheet_position=1)
    book.add("raw_source_row", source_row_id=source, sheet_name="Purchase invoices", excel_row=2, row_role="detail",
             cells='{"N":{"type":"f","formula":"=1/8","cached":0.125}}')
    book.add("fact_purchase_invoice", source_row_id=source, vendor_invoice_no="A1", invoice_date=None,
             invoice_total=Decimal("0.1250"), amount_paid=Decimal("0.0000"), payment_ref=None)
    if invalid_issue:
        book.issue(source, "test_bad_issue", "An invalid severity triggers a late failure.", severity="bad")
    return ValidatedWorkbook(book, (), (), 1)


def test_ingestion_persists_exact_decimals_and_replay_is_a_noop(tmp_path):
    path = tmp_path / "ledgerflow.duckdb"
    initial = staged()
    with open_database(path) as connection:
        initialize_schema(connection)
        result = persist_workbook(connection, initial)
        replay = persist_workbook(connection, staged())
        assert result.status == "imported"
        assert replay.status == "already_imported"
        assert replay.workbook_id == result.workbook_id
        assert replay.table_counts == result.table_counts
    with open_database(path, read_only=True) as connection:
        assert workbook_counts(connection, result.workbook_id) == result.table_counts
        assert connection.execute("""
            SELECT invoice_date, invoice_total, amount_paid, payment_ref, excel_row
            FROM ledgerflow.fact_purchase_invoice JOIN ledgerflow.raw_source_row USING (workbook_id, source_row_id)
        """).fetchone() == (None, Decimal("0.1250"), Decimal("0.0000"), None, 2)


def test_late_constraint_failure_rolls_back_only_the_attempted_workbook():
    with duckdb.connect(":memory:") as connection:
        initialize_schema(connection)
        first = persist_workbook(connection, staged())
        broken = staged(digest="b" * 64, invalid_issue=True)
        with pytest.raises(duckdb.ConstraintException):
            persist_workbook(connection, broken)
        assert connection.execute("SELECT count(*) FROM duckdb_views() WHERE starts_with(view_name, '_ledgerflow_')").fetchone() == (0,)
        assert all(count == 0 for count in workbook_counts(connection, broken.prepared.workbook_id).values())
        assert workbook_counts(connection, first.workbook_id) == first.table_counts
        assert persist_workbook(connection, staged(digest="b" * 64)).status == "imported"


def test_ingestion_rejects_identical_source_and_destination(tmp_path):
    path = tmp_path / "unusual.duckdb"
    path.write_bytes(b"source data")
    with pytest.raises(ValueError, match="separate"):
        ingest_workbook(path, path)
    assert path.read_bytes() == b"source data"


def test_bulk_decimal_precision_comes_from_schema_instead_of_sampling():
    with duckdb.connect(":memory:") as connection:
        initialize_schema(connection)
        run = staged()
        persist_workbook(connection, run)
        book_id = run.prepared.workbook_id
        source = run.rows("raw_source_row")[0]["source_row_id"]
        connection.execute("SET pandas_analyze_sample=1")
        rows = [{"workbook_id": book_id, "source_row_id": source, "source_column": column,
                 "metric_name": "Synthetic control", "unit": "currency", "reported_value": amount}
                for column, amount in enumerate((Decimal("0.0001"), Decimal("9999999999999999.1234")), 1)]
        connection.execute("BEGIN TRANSACTION")
        _insert_batch(connection, "control_reported_metric", rows)
        connection.execute("COMMIT")
        assert connection.execute("SELECT max(reported_value) FROM ledgerflow.control_reported_metric").fetchone() == (
            Decimal("9999999999999999.1234"),
        )
