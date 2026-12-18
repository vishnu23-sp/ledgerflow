from uuid import uuid4

import duckdb

from ledgerflow.db.verify import IntegrityReport, _check_bank, _check_raw, _check_sales_groups
from ledgerflow.ingestion.explore import Cell, Row, Section, SectionSpec, Sheet


def test_monthly_sales_controls_use_date_grain_and_detect_changed_total():
    book = uuid4()
    channel = Section(SectionSpec(1), ("Channel", "Nov-2026", "Total"),
                      (Row(2, (Cell("Dine-in", "s"), Cell(12, "n"), Cell(12, "n"))),), ())
    with duckdb.connect(":memory:") as connection:
        connection.execute("""
            CREATE SCHEMA ledgerflow;
            CREATE TABLE ledgerflow.fact_daily_sale (workbook_id UUID, channel VARCHAR, sale_date DATE, net_sales DECIMAL(20,4));
        """)
        connection.execute("INSERT INTO ledgerflow.fact_daily_sale VALUES (?, 'Dine-in', DATE '2026-11-30', 12)", [book])
        correct = IntegrityReport(book, "a" * 64, {})
        _check_sales_groups(connection, correct, channel, "channel")
        assert correct.failures == []
        connection.execute("UPDATE ledgerflow.fact_daily_sale SET net_sales = 13")
        changed = IntegrityReport(book, "a" * 64, {})
        _check_sales_groups(connection, changed, channel, "channel")
        assert changed.failures == ["Sales control differs at Summary row 2 for Nov-2026."]


def test_formula_provenance_detects_changed_cached_value():
    book = uuid4()
    source = {"Sample": Sheet("Sample", (Row(1, (Cell("=1-1", "f", "General", 0),)),), 1, 1)}
    with duckdb.connect(":memory:") as connection:
        connection.execute("""
            CREATE SCHEMA ledgerflow;
            CREATE TABLE ledgerflow.raw_worksheet (workbook_id UUID, sheet_name VARCHAR, sheet_position INT);
            CREATE TABLE ledgerflow.raw_source_row (workbook_id UUID, sheet_name VARCHAR, excel_row INT, cells JSON);
        """)
        connection.execute("INSERT INTO ledgerflow.raw_worksheet VALUES (?, 'Sample', 1)", [book])
        connection.execute("INSERT INTO ledgerflow.raw_source_row VALUES (?, 'Sample', 1, ?)", [
            book, '{"A":{"type":"f","formula":"=1-1","number_format":"General","cached":5}}',
        ])
        report = IntegrityReport(book, "a" * 64, {})
        _check_raw(connection, report, source)
        assert report.checks["formula_provenance"] == 1
        assert report.failures == ["Stored cell evidence differs at Sample row 1, column A."]


def test_bank_running_balance_is_workbook_scoped_and_checks_allocations():
    book, other, raw_id, other_raw_id, move, other_move = [uuid4() for _ in range(6)]
    with duckdb.connect(":memory:") as connection:
        connection.execute("""
            CREATE SCHEMA ledgerflow;
            CREATE TABLE ledgerflow.control_reported_metric (workbook_id UUID, metric_name VARCHAR, reported_value DECIMAL(20,4));
            CREATE TABLE ledgerflow.raw_source_row (workbook_id UUID, source_row_id UUID, excel_row INT);
            CREATE TABLE ledgerflow.fact_bank_transaction (workbook_id UUID, source_row_id UUID, bank_transaction_id UUID,
                deposit DECIMAL(20,4), withdrawal DECIMAL(20,4), reported_balance DECIMAL(20,4));
            CREATE TABLE ledgerflow.recon_bank_allocation (workbook_id UUID, bank_transaction_id UUID, payout_id UUID,
                purchase_invoice_id UUID, allocated_amount DECIMAL(20,4));
        """)
        connection.executemany("INSERT INTO ledgerflow.raw_source_row VALUES (?, ?, 2)", [(book, raw_id), (other, other_raw_id)])
        connection.executemany("INSERT INTO ledgerflow.control_reported_metric VALUES (?, ?, ?)", [
            (other, "statement opening balance", 100), (book, "statement opening balance", 100), (book, "Bank closing balance", 110),
        ])
        connection.executemany("INSERT INTO ledgerflow.fact_bank_transaction VALUES (?, ?, ?, ?, NULL, ?)", [
            (other, other_raw_id, other_move, 50, 150), (book, raw_id, move, 10, 110),
        ])
        report = IntegrityReport(book, "a" * 64, {"fact_bank_transaction": 1})
        _check_bank(connection, report)
        assert report.failures == []
        connection.execute("INSERT INTO ledgerflow.recon_bank_allocation VALUES (?, ?, ?, NULL, 9.99)", [book, move, uuid4()])
        changed = IntegrityReport(book, "a" * 64, {"fact_bank_transaction": 1})
        _check_bank(connection, changed)
        assert changed.failures == ["A reconciled bank movement has an invalid allocation amount or direction."]
