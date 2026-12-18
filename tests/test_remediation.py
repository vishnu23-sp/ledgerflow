from datetime import date
from decimal import Decimal
from uuid import uuid4

import duckdb
import pytest

from ledgerflow.db.remediate import _comparison, _update_fact
from ledgerflow.ingestion.explore import Cell, Row, Section, SectionSpec
from ledgerflow.ingestion.remediation_rules import (
    BANK, OUTLETS, PAYABLES, PAYOUTS, PETTY, PURCHASE, SALES, VARIANCE, VENDORS,
    RemediationPlan, _dates, _locations, _payments, _tax_rounding, identify_narrated_vendor, invoice_in_narration,
)


def section(headings, items):
    return Section(SectionSpec(1), tuple(headings), tuple(
        Row(number, tuple(Cell(item, "s" if isinstance(item, str) else "n") for item in values))
        for number, values in items
    ), ())


@pytest.mark.parametrize(("summary_term", "peer_due", "resolved"), [
    (7, date(2026, 9, 27), True), (14, date(2026, 9, 27), False), (7, date(2026, 9, 28), False),
])
def test_due_date_rule_requires_corroborating_terms_and_peer_invoice(summary_term, peer_due, resolved):
    tables = {
        PURCHASE: section(("Vendor ID", "Invoice date", "Due date"), [
            (2, ("V1", "09/10/26", date(2026, 10, 16))), (3, ("V1", date(2026, 9, 20), peer_due)),
        ]),
        VENDORS: section(("Vendor ID", "Credit days"), [(2, ("V1", 7))]),
        PAYABLES: section(("Vendor ID", "Credit days"), [(4, ("V1", summary_term))]),
    }
    plan = RemediationPlan()
    _dates(plan, tables, {2})
    assert plan.dates == ({2: date(2026, 10, 9)} if resolved else {})
    assert plan.review[0].disposition == ("resolved" if resolved else "unresolved")


def test_location_resolution_requires_unique_pos_totals_even_with_a_cashier_match():
    day = date(2026, 9, 20)
    tables = {
        OUTLETS: section(("Outlet code", "Cashiers"), [(2, ("OUT1", "Cashier One")), (3, ("OUT2", "Cashier Two"))]),
        PETTY: section(("Outlet", "Paid by (cashier)"), [(2, ("out1", "Cashier One"))]),
        VARIANCE: section(("Outlet", "Cashier", "Date", "Cash as per POS", "UPI as per POS"), [
            (2, ("Variant", "Cashier One", day, 100, 200)), (3, ("Other variant", "Cashier One", day, 50, 60)),
        ]),
        SALES: section(("Outlet code", "Date", "Channel", "Cash", "UPI"), [
            (2, ("OUT1", day, "Dine-in", 50, 140)), (3, ("OUT1", day, "Takeaway", 50, 60)),
            (4, ("OUT2", day, "Dine-in", 50, 60)), (5, ("Other", day, "Dine-in", 50, 60)),
        ]),
    }
    plan = RemediationPlan()
    _locations(plan, tables, [(PETTY, 2), (VARIANCE, 2), (VARIANCE, 3)])
    assert {key: change.master_row for key, change in plan.locations.items()} == {(PETTY, 2): 2, (VARIANCE, 2): 2}
    assert plan.review[-1].disposition == "unresolved"


def test_narration_matching_refuses_colliding_suppliers_and_partial_invoice_tokens():
    names = {"one": ("north", "market", "supplies"), "two": ("north", "market", "foods")}
    assert identify_narrated_vendor("NEFT DR North Market INV1", names) == (None, ())
    vendor, tail = identify_narrated_vendor("NEFT DR North Market Supplies INV-123", names)
    assert vendor == "one"
    assert invoice_in_narration("INV-123", tail)
    assert not invoice_in_narration("INV-12", tail)
    assert identify_narrated_vendor("NEFT CR North Market Supplies INV-123", names) == (None, ())


def test_bank_review_recovers_a_shared_debit_but_does_not_post_generic_narration():
    day = date(2026, 9, 20)
    tables = {
        PURCHASE: section(("Vendor ID", "Invoice date", "Vendor invoice no", "Payment ref", "Amount paid"), [
            (2, ("V1", day, "INV-101", "B101", 90)), (3, ("V1", day, "INV-102", None, 30)),
            (4, ("V1", day, "INV-103", None, 17)),
        ]),
        VENDORS: section(("Vendor ID", "Vendor name"), [(2, ("V1", "North Market Supplies"))]),
        BANK: section(("Ref no", "Txn date", "Withdrawal (Dr)", "Deposit (Cr)", "Narration"), [
            (2, ("B101", day, 120, None, "NEFT DR North Market INV-101 INV-102")),
            (3, ("B102", day, 17, None, "NEFT DR North Market Bill Pmt")),
        ]),
    }
    plan = RemediationPlan()
    _payments(plan, tables, {3, 4}, {2})
    assert plan.payment_references == {3: 2}
    assert {item.row: item.disposition for item in plan.review} == {2: "resolved", 3: "resolved", 4: "partially_resolved"}
    assert _comparison(plan, False, True)["missing_vendor_references"]["open_at_end"] == 1


@pytest.mark.parametrize(("days", "classification"), [(3, "valid_business_exception"), (2, "unresolved")])
def test_tax_rounding_requires_every_pos_day_and_exact_weekly_rollups(days, classification):
    tables = {
        OUTLETS: section(("Outlet code", "Swiggy restaurant ID", "Zomato restaurant ID"), [(2, ("OUT1", "SHOP1", None))]),
        PAYOUTS: section(("Aggregator", "Restaurant ID", "Period from", "Period to", "Commission", "GST on commission (18%)"), [
            (2, ("Swiggy", "SHOP1", date(2026, 9, 1), date(2026, 9, 3), Decimal("0.09"), Decimal("0.03"))),
        ]),
        SALES: section(("Outlet code", "Channel", "Date", "Aggregator commission", "GST on commission"), [
            (n + 1, ("OUT1", "Swiggy", date(2026, 9, n), Decimal("0.03"), Decimal("0.01"))) for n in range(1, days + 1)
        ]),
    }
    plan = RemediationPlan()
    _tax_rounding(plan, tables, {2})
    assert plan.review[0].disposition == classification
    assert plan.review[0].status == ("accepted_exception" if days == 3 else "open")


def test_guarded_update_preserves_referencing_rows_and_rolls_back_on_conflict():
    book, source = uuid4(), uuid4()
    with duckdb.connect(":memory:") as connection:
        connection.execute("""
            CREATE SCHEMA ledgerflow;
            CREATE TABLE ledgerflow.fact_purchase_invoice (workbook_id UUID, source_row_id UUID, invoice_date DATE,
                PRIMARY KEY (workbook_id, source_row_id));
            CREATE TABLE ledgerflow.test_link (workbook_id UUID, source_row_id UUID,
                FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.fact_purchase_invoice);
        """)
        connection.execute("INSERT INTO ledgerflow.fact_purchase_invoice VALUES (?, ?, NULL)", [book, source])
        connection.execute("INSERT INTO ledgerflow.test_link VALUES (?, ?)", [book, source])
        connection.execute("BEGIN TRANSACTION")
        _update_fact(connection, book, "fact_purchase_invoice", "invoice_date", source, date(2026, 9, 9))
        with pytest.raises(ValueError, match="exactly one empty normalized field"):
            _update_fact(connection, book, "fact_purchase_invoice", "invoice_date", source, date(2026, 9, 10))
        connection.execute("ROLLBACK")
        assert connection.execute("SELECT invoice_date FROM ledgerflow.fact_purchase_invoice").fetchone() == (None,)
        assert connection.execute("SELECT count(*) FROM ledgerflow.test_link").fetchone() == (1,)
