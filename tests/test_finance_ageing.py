from datetime import date, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.finance.ageing import AgeBucket, age_invoice, analyze_ageing
from ledgerflow.finance.common import Dimension, SourceRef, open_finance
from ledgerflow.finance.payables import InvoiceBalance, InvoiceStatus, PaymentEvidence, analyze_payables
from test_finance_aggregators import records, workbook
from test_finance_sales import DATABASE, dec


CUTOFF = date(2026, 11, 30)
VENDOR = Dimension(uuid4(), "V1", "Synthetic vendor", "category")
LOCATION = Dimension(uuid4(), "X", "Synthetic outlet", "outlet")


def invoice(due, amount):
    return InvoiceBalance(uuid4(), "INV1", VENDOR, LOCATION, None, date(2026, 8, 1), due, Decimal(100),
                          Decimal(100) - amount if amount is not None else None, amount, amount,
                          InvoiceStatus.PARTIAL, None, PaymentEvidence.MISSING_REFERENCE, None, (), (), SourceRef("Invoices", 2))


@pytest.mark.parametrize(("elapsed", "expected"), [
    (0, AgeBucket.NOT_YET_DUE), (1, AgeBucket.FROM_1_TO_30), (30, AgeBucket.FROM_1_TO_30),
    (31, AgeBucket.FROM_31_TO_60), (60, AgeBucket.FROM_31_TO_60), (61, AgeBucket.FROM_61_TO_90),
    (90, AgeBucket.FROM_61_TO_90), (91, AgeBucket.OVER_90),
])
def test_ageing_boundaries(elapsed, expected):
    result = age_invoice(invoice(CUTOFF - timedelta(days=elapsed), Decimal("1.01")), CUTOFF)
    assert result.bucket == expected and result.days_overdue == elapsed


def test_paid_missing_due_dates_and_credits_are_classified():
    assert age_invoice(invoice(CUTOFF, Decimal(0)), CUTOFF) is None
    for due, balance in ((None, Decimal(100)), (CUTOFF, None), (CUTOFF, Decimal(-1))):
        assert age_invoice(invoice(due, balance), CUTOFF).bucket == AgeBucket.UNCLASSIFIED


def test_ageing_verifies_against_workbook_aging_controls(workbook):
    invoices = records(workbook, "Purchase invoices")
    remaining = [(row["Due date"].date(), dec(row["Balance due"])) for row in invoices if dec(row["Balance due"]) > 0]
    total_control = next(row for row in workbook["Vendor payables"].values if row and str(row[0]).casefold() == "total")
    with open_finance(DATABASE) as data:
        result = analyze_ageing(data)
        assert result.reporting_date == CUTOFF and result.value.age_on == CUTOFF
        assert result.value.balances_reconcile
        assert [bucket.amount for bucket in result.value.bucket_totals[:5]] == [dec(item) for item in total_control[8:13]]
        assert result.value.overdue == sum(amount for due, amount in remaining if due < CUTOFF)
        assert result.value.upcoming_amount == sum(amount for due, amount in remaining if CUTOFF < due <= CUTOFF + timedelta(days=7))
        assert result.value.outstanding == analyze_payables(data).value.totals.outstanding
        assert all(item.invoice.outstanding > 0 for item in result.value.oldest_overdue)
        scenario = analyze_ageing(data, age_on=CUTOFF + timedelta(days=7)).value
        assert scenario.projected and scenario.outstanding == result.value.outstanding
        with pytest.raises(ValueError, match="Historical"):
            analyze_ageing(data, age_on=CUTOFF - timedelta(days=1))
