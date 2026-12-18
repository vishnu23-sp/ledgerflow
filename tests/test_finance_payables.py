from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.finance.bank_evidence import BankLink
from ledgerflow.finance.common import SourceRef, open_finance
from ledgerflow.finance.payables import InvoiceStatus, PaymentEvidence, PayablesQuery, analyze_payables, classify_invoice, payment_evidence
from test_finance_aggregators import records, workbook
from test_finance_sales import DATABASE, dec


CUTOFF = date(2026, 11, 30)


@pytest.mark.parametrize(("paid", "status", "outstanding"), [
    ("0", InvoiceStatus.UNPAID, "100"), ("75", InvoiceStatus.PARTIAL, "25"),
    ("100", InvoiceStatus.PAID, "0"), ("101", InvoiceStatus.ADJUSTMENT, "-1"),
    (None, InvoiceStatus.UNKNOWN, None),
])
def test_invoice_arithmetic(paid, status, outstanding):
    assert classify_invoice(Decimal(100), Decimal(paid) if paid else None) == (
        status, Decimal(outstanding) if outstanding is not None else None,
    )


def test_payment_evidence_allocates_share_once_and_rejects_uncertain_references():
    link = BankLink(uuid4(), CUTOFF, CUTOFF, "BANK-123", "vendor", Decimal(100), Decimal(40), True, SourceRef("Bank statement", 2))
    assert payment_evidence(Decimal(40), "bank-123", (link,), (), CUTOFF) == (PaymentEvidence.VERIFIED, Decimal(40))
    assert payment_evidence(Decimal(40), None, (), (), CUTOFF)[0] == PaymentEvidence.MISSING_REFERENCE
    assert payment_evidence(Decimal(40), "bank-123", (link, link), (), CUTOFF)[0] == PaymentEvidence.DISCREPANCY
    assert payment_evidence(Decimal(40), "bank-123", (), ("vendor_payment_group_amount_difference",), CUTOFF)[0] == PaymentEvidence.DISCREPANCY


def test_payables_snapshot_matches_independent_invoice_rows_and_preserves_open_cases(workbook):
    invoices = records(workbook, "Purchase invoices")
    expected = sum(dec(row["Invoice total"]) - dec(row["Amount paid"]) for row in invoices)
    vendors = {row["Vendor ID"] for row in invoices if dec(row["Invoice total"]) > dec(row["Amount paid"])}
    with open_finance(DATABASE) as data:
        report = analyze_payables(data)
        value = report.value
        assert value.totals.outstanding == expected == value.workbook_outstanding_control
        assert value.totals.vendors_with_outstanding == len(vendors)
        assert value.totals.recorded_paid == sum(dec(row["Amount paid"]) for row in invoices)
        assert sum(item.totals.outstanding for item in value.groups) == expected
        assert value.totals.payment_evidence[PaymentEvidence.MISSING_REFERENCE] == 2
        assert value.totals.payment_evidence[PaymentEvidence.DISCREPANCY] == 1
        assert sum(value.totals.invoice_statuses.values()) == len(invoices)
        partial = analyze_payables(data, PayablesQuery(invoice_statuses=(InvoiceStatus.PARTIAL,)))
        assert all(invoice.recorded_paid > 0 and invoice.outstanding > 0 for invoice in partial.value.invoices)
        with pytest.raises(ValueError, match="unknown"):
            analyze_payables(data, PayablesQuery(vendors=("test missing supplier",)))
        with pytest.raises(ValueError, match="Historical"):
            analyze_payables(data, PayablesQuery(reporting_date=date(2026, 10, 31)))
