from datetime import date
from decimal import Decimal

import duckdb
import pytest

from ledgerflow.db import initialize_schema


DAY = date(2026, 11, 30)


@pytest.fixture
def database():
    with duckdb.connect(":memory:") as connection:
        initialize_schema(connection)
        yield connection


def workbook(database, digest="a" * 64, file_name="synthetic.xlsx"):
    return database.execute(
        "INSERT INTO ledgerflow.raw_workbook (file_name, sha256, currency_code) VALUES (?, ?, 'INR') RETURNING workbook_id",
        [file_name, digest],
    ).fetchone()[0]


def source(database, book, row_number, *, role="detail"):
    database.execute("""
        INSERT INTO ledgerflow.raw_worksheet VALUES (?, 'Synthetic rows', 1)
        ON CONFLICT (workbook_id, sheet_name) DO NOTHING
    """, [book])
    return database.execute("""
        INSERT INTO ledgerflow.raw_source_row (workbook_id, sheet_name, excel_row, row_role, cells)
        VALUES (?, 'Synthetic rows', ?, ?, ?) RETURNING source_row_id
    """, [book, row_number, role, '{"B":{"type":"f","formula":"=1-1","cached":0}}']).fetchone()[0]


def vendor(database, book, row, code):
    return database.execute("""
        INSERT INTO ledgerflow.dim_vendor (workbook_id, source_row_id, vendor_code, vendor_name)
        VALUES (?, ?, ?, 'Synthetic supplier') RETURNING vendor_id
    """, [book, row, code]).fetchone()[0]


def invoice(database, book, row, supplier, number, amount=Decimal("0.1000")):
    return database.execute("""
        INSERT INTO ledgerflow.fact_purchase_invoice
            (workbook_id, source_row_id, vendor_id, vendor_invoice_no, invoice_total, payment_ref)
        VALUES (?, ?, ?, ?, ?, 'SYNTHETIC-PAYMENT') RETURNING purchase_invoice_id
    """, [book, row, supplier, number, amount]).fetchone()[0]


def account(database, book, row):
    return database.execute("""
        INSERT INTO ledgerflow.dim_account (workbook_id, source_row_id, account_label, account_type)
        VALUES (?, ?, 'Synthetic account', 'Current account') RETURNING account_id
    """, [book, row]).fetchone()[0]


def movement(database, book, row, bank_account, withdrawal, deposit):
    return database.execute("""
        INSERT INTO ledgerflow.fact_bank_transaction
            (workbook_id, source_row_id, account_id, transaction_date, withdrawal, deposit)
        VALUES (?, ?, ?, ?, ?, ?) RETURNING bank_transaction_id
    """, [book, row, bank_account, DAY, withdrawal, deposit]).fetchone()[0]


def test_schema_can_be_reapplied_and_has_fixed_point_financial_fields(database):
    initialize_schema(database)
    actual, = database.execute("""
        SELECT count(*) FROM information_schema.tables WHERE table_schema = 'ledgerflow'
    """).fetchone()
    assert actual == 18
    columns = dict(database.execute("""
        SELECT column_name, data_type FROM information_schema.columns
        WHERE table_schema = 'ledgerflow' AND table_name = 'fact_purchase_invoice'
    """).fetchall())
    assert columns["invoice_total"] == "DECIMAL(20,4)"
    assert columns["gst_rate"] == "DECIMAL(9,6)"
    assert columns["due_date"] == "DATE"


def test_failed_schema_bootstrap_rolls_back_new_tables():
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE SCHEMA ledgerflow; CREATE TABLE ledgerflow.raw_worksheet (wrong_column INTEGER)")
        with pytest.raises(duckdb.Error):
            initialize_schema(connection)
        assert connection.execute("""
            SELECT table_name FROM information_schema.tables WHERE table_schema = 'ledgerflow'
        """).fetchall() == [("raw_worksheet",)]


def test_source_hash_row_replay_and_cross_workbook_provenance(database):
    first = workbook(database)
    row = source(database, first, 2)
    with pytest.raises(duckdb.ConstraintException):
        workbook(database, file_name="renamed.xlsx")
    with pytest.raises(duckdb.ConstraintException):
        source(database, first, 2)
    second = workbook(database, digest="b" * 64)
    with pytest.raises(duckdb.ConstraintException):
        vendor(database, second, row, "V-1")
    data = database.execute("""
        SELECT sheet_name, excel_row, cells->>'$.B.formula', cells->>'$.B.cached'
        FROM ledgerflow.raw_source_row WHERE source_row_id = ?
    """, [row]).fetchone()
    assert data == ("Synthetic rows", 2, "=1-1", "0")


def test_invoice_identity_is_vendor_scoped_and_ambiguous_fields_can_remain_null(database):
    book = workbook(database)
    a = vendor(database, book, source(database, book, 2), "V-1")
    b = vendor(database, book, source(database, book, 3), "V-2")
    row = source(database, book, 4)
    invoice(database, book, row, a, "INV-1")
    invoice(database, book, source(database, book, 5), b, "INV-1")
    unresolved_row = source(database, book, 6)
    unresolved = invoice(database, book, unresolved_row, None, "INV-2")
    with pytest.raises(duckdb.ConstraintException):
        invoice(database, book, source(database, book, 7), a, "INV-1")
    with pytest.raises(duckdb.ConstraintException):
        invoice(database, book, row, a, "INV-REPLAY")
    assert database.execute("""
        SELECT invoice_date, vendor_id, location_id FROM ledgerflow.fact_purchase_invoice
        WHERE purchase_invoice_id = ?
    """, [unresolved]).fetchone() == (None, None, None)
    database.execute("""
        INSERT INTO ledgerflow.audit_data_issue
            (workbook_id, source_row_id, source_column, issue_key, issue_code, classification, severity, explanation)
        VALUES (?, ?, 2, 'date-6-2', 'ambiguous_date', 'potential_anomaly', 'high', 'Two plausible dates')
    """, [book, unresolved_row])
    assert database.execute("SELECT status FROM ledgerflow.audit_data_issue").fetchone() == ("open",)


@pytest.mark.parametrize(("withdrawal", "deposit"), [(None, None), (1, 2), (-1, None), (None, 0)])
def test_invalid_bank_directions_are_rejected(database, withdrawal, deposit):
    book = workbook(database)
    bank_account = account(database, book, source(database, book, 2))
    with pytest.raises(duckdb.ConstraintException):
        movement(database, book, source(database, book, 3), bank_account, withdrawal, deposit)


def test_verified_allocations_support_one_debit_for_multiple_invoices(database):
    book = workbook(database)
    supplier = vendor(database, book, source(database, book, 2), "V-1")
    bank_account = account(database, book, source(database, book, 3))
    debit = movement(database, book, source(database, book, 4), bank_account, Decimal("0.30"), None)
    a = invoice(database, book, source(database, book, 5), supplier, "S1", Decimal("0.10"))
    b = invoice(database, book, source(database, book, 6), supplier, "S2", Decimal("0.20"))
    insert = """INSERT INTO ledgerflow.recon_bank_allocation
                (workbook_id, bank_transaction_id, purchase_invoice_id, allocated_amount, match_method)
                VALUES (?, ?, ?, ?, 'synthetic shared reference')"""
    database.execute(insert, [book, debit, a, Decimal("0.10")])
    database.execute(insert, [book, debit, b, Decimal("0.20")])
    with pytest.raises(duckdb.ConstraintException):
        database.execute(insert, [book, debit, a, Decimal("0.10")])
    with pytest.raises(duckdb.ConstraintException):
        database.execute(insert, [book, debit, None, Decimal("0.10")])
    actual, expected, row_count = database.execute("""
        SELECT sum(link.allocated_amount), max(bank.withdrawal), count(*)
        FROM ledgerflow.recon_bank_allocation AS link
        JOIN ledgerflow.fact_bank_transaction AS bank USING (workbook_id, bank_transaction_id)
    """).fetchone()
    assert (actual, expected, row_count) == (Decimal("0.3000"), Decimal("0.3000"), 2)


def test_pending_payout_keeps_null_receipt_and_requires_ordered_period(database):
    book = workbook(database)
    row = source(database, book, 2)
    statement = """
        INSERT INTO ledgerflow.fact_aggregator_payout
            (workbook_id, source_row_id, source_platform, settlement_id, period_start, period_end, expected_payout, source_status)
        VALUES (?, ?, 'Synthetic delivery', 'SET-A', ?, ?, 50.15, 'Pending')
        RETURNING expected_payout, amount_received, reported_difference, utr
    """
    past = date(2026, 11, 23)
    with pytest.raises(duckdb.ConstraintException):
        database.execute(statement, [book, row, DAY, past])
    assert database.execute(statement, [book, row, past, DAY]).fetchone() == (
        Decimal("50.1500"), None, None, None,
    )
