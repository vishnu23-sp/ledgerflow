from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest

from ledgerflow.ingestion.explore import Cell, Row, Section, SectionSpec
from ledgerflow.ingestion.quality import (
    Audit, audit_date, audit_equation, audit_numeric, check_date, decimal_number,
    name_index, resolve_name,
)
from ledgerflow.ingestion.reconciliation import _bank, aging_bucket
from ledgerflow.ingestion.restaurant_checks import audit_restaurant


def table(headings, records, summaries=()):
    def build_rows(values):
        return tuple(Row(number, tuple(Cell(item, "s" if isinstance(item, str) else "n") for item in row))
                     for number, row in values)

    return Section(SectionSpec(1), headings, build_rows(records), build_rows(summaries))


@pytest.mark.parametrize(("raw", "expected"), [
    (datetime(2026, 9, 1), ("excel_date", date(2026, 9, 1))),
    ("2026-09-13", ("text_date", date(2026, 9, 13))),
    ("13 Sep 2026", ("text_date", date(2026, 9, 13))),
    ("13/09/26", ("text_date", date(2026, 9, 13))),
    ("09/13/26", ("text_date", date(2026, 9, 13))),
    ("03/09/26", ("ambiguous", None)),
    ("31-02-2026", ("invalid", None)),
    (45000, ("invalid", None)),
    (" ", ("missing", None)),
])
def test_date_diagnosis(raw, expected):
    assert check_date(raw) == expected


@pytest.mark.parametrize(("days", "label"), [
    (-1, "Not yet due"), (0, "Not yet due"), (1, "Overdue 1-30 days"), (30, "Overdue 1-30 days"),
    (31, "Overdue 31-60 days"), (60, "Overdue 31-60 days"), (61, "Overdue 61-90 days"),
    (90, "Overdue 61-90 days"), (91, "Overdue 90+ days"),
])
def test_aging_boundaries(days, label):
    cutoff = date(2026, 11, 30)
    assert aging_bucket(cutoff - timedelta(days=days), cutoff) == label


def test_numeric_distinguishes_zero_text_and_invalid_input():
    assert decimal_number(0) == Decimal(0)
    assert decimal_number(None) is None
    assert decimal_number(True) is None
    assert decimal_number("11.25") is None
    assert decimal_number("11.25", allow_text=True) == Decimal("11.25")
    assert decimal_number("1,11", allow_text=True) is None
    assert decimal_number(float("nan")) is None
    audit = Audit()
    records = table(("Amount",), [(2, (-5,)), (3, ("5.00",)), (4, ("INR?",)), (5, (0,))])
    audit_numeric(audit, "Source", records, "Amount")
    assert {finding.code: finding.example_rows for finding in audit.findings} == {
        "unexpected_numeric_range": (2,), "numeric_value_stored_as_text": (3,), "invalid_number": (4,),
    }


def test_name_comparison_keeps_collisions_unresolved():
    master = table(("ID", "Name"), [(2, ("O1", "First Café")), (3, ("O2", "FIRST-CAFÉ")), (4, ("O3", "Food Court"))])
    names = name_index(master, "Name", "ID")
    assert resolve_name("first café", names) == ("ambiguous", None)
    assert resolve_name("  food–court  ", names) == ("matched", "o3")
    assert resolve_name("foodcourt", names) == ("unmatched", None)
    assert resolve_name("", names) == ("missing", None)


def test_equations_flag_difference_and_missing_but_keep_one_cent_tolerance():
    sample = table(("Gross", "Tax", "Amount"), [
        (2, (10, 2, 12)), (3, (10, 2, 12.01)), (4, (10, 2, 12.02)), (5, (10, None, 10)),
    ])
    audit = Audit()
    audit_equation(audit, "Sample", sample, "Amount", (("Gross", 1), ("Tax", 1)))
    assert audit.metrics["equations_checked"] == {"Sample.Amount": 3}
    assert [(item.code, item.example_rows) for item in audit.findings] == [
        ("calculation_mismatch", (4,)), ("calculation_inputs_unavailable", (5,)),
    ]


def test_empty_section_and_missing_workbook_report_different_states():
    audit = Audit()
    sample = table(("Date", "Amount"), [])
    audit_date(audit, "Empty", sample, "Date")
    audit_numeric(audit, "Empty", sample, "Amount")
    assert audit.result()["findings"] == []
    with pytest.raises(ValueError, match="Missing configured worksheets"):
        audit_restaurant({})


def test_bank_uses_token_direction_and_grouped_invoice_amounts():
    day = date(2026, 11, 30)
    tables = {
        "Bank statement": table(
            ("Txn date", "Value date", "Narration", "Ref no", "Deposit (Cr)", "Withdrawal (Dr)", "Balance"),
            [(3, (day, day, "SETTLE UTR123", "B1", 12, None, 112)),
             (4, (day, day, "OTHER UTR1234", "B2", 5, None, 117)),
             (5, (day, day, "PAYMENT", "P1", None, 7, 110)),
             (6, (day, day, "PAYMENT", "P2", None, 7, 104))],
            [(2, (day, day, "Opening balance", None, None, None, 100))],
        ),
        "Bank accounts": table(("Type", "Opening balance 1 Sep"), [(2, ("Current account", 100))]),
        "Aggregator payouts": table(("UTR", "Amount received", "Payout date"), [(2, ("UTR123", 12, day))]),
        "Purchase invoices": table(("Payment ref", "Amount paid"), [(2, ("P1", 3)), (3, ("P1", 4)), (4, ("P2", 5))]),
    }
    audit = Audit()
    _bank(audit, tables)
    assert audit.metrics["payouts_with_unique_bank_credit"] == 1
    assert audit.metrics["vendor_payment_groups_with_unique_bank_debit"] == 2
    assert {item.code: item.example_rows for item in audit.findings} == {
        "bank_running_balance_difference": (6,), "payment_reference_shared": (2, 3),
        "vendor_payment_group_amount_difference": (4,),
    }
