from dataclasses import replace
from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.finance.common import SourceRef
from ledgerflow.finance.tender_variance import analyze_tender_variance
from ledgerflow.finance.traceability import trace_report, trace_sources
from ledgerflow.finance.verification import CalculationVerification, verify_calculations
from test_finance_bank import finance
from test_finance_sales import DATABASE, WORKBOOK


def test_independent_calculation_verification_on_original_workbook():
    if not WORKBOOK.is_file() or not DATABASE.is_file():
        pytest.skip("Original workbook and remediated DuckDB snapshot are required.")
    report = verify_calculations(WORKBOOK, DATABASE)
    assert report.verified, [item for item in report.checks if item.status != "matched"]
    checks = {item.metric: item for item in report.checks}
    assert checks["Zomato 2026-10 bank-verified receipts"].workbook_value == (38, Decimal("2300066.65"))
    assert checks["Vendor outstanding and vendor count"].workbook_value == (Decimal("4211215.50"), 41)
    assert checks["Seven-day cash scenario closing balances"].workbook_value[-1] == Decimal("19540992.84")
    assert len(checks["Bank statement movement totals"].evidence) == 2087


def test_verification_distinguishes_disagreement_from_unavailable_control():
    sample = CalculationVerification(uuid4(), "0" * 64, ())
    sample.check("mismatch", Decimal(10), Decimal(9))
    sample.check("unavailable", None, None)
    sample.check("zero", Decimal(0), Decimal(0))
    assert not sample.verified
    assert [item.status for item in sample.checks] == ["difference", "unavailable", "matched"]


def test_trace_preserves_excel_formula_cache_and_original_review(finance):
    row = SourceRef("Cash-UPI variance", 2)
    audit = SourceRef("Purchase invoices", 30)
    missing = SourceRef("Cash-UPI variance", 999999)
    trace = trace_sources(finance, [missing, audit, row, row])
    assert trace.workbook.workbook_id == finance.workbook_id and len(trace.workbook.sha256) == 64
    assert trace.missing == (missing,) and len(trace.rows) == 2
    formula = next(cell for cell in trace.rows[0].cells if cell.address.endswith("!H2"))
    assert formula.formula == "=F2-D2" and formula.cached_value == 20 and formula.excel_type == "f"
    assert trace.rows[1].review[0].issue_code == "payment_evidence_missing" and trace.rows[1].review[0].status == "open"


def test_report_trace_is_workbook_scoped_and_rejects_invalid_rows(finance):
    report = analyze_tender_variance(finance)
    trace = trace_report(finance, report)
    assert not trace.missing and len(trace.rows) == len(report.source_evidence)
    with pytest.raises(ValueError, match="workbook snapshot"):
        trace_report(finance, replace(report, workbook_id=uuid4()))
    with pytest.raises(ValueError, match="positive Excel row"):
        trace_sources(finance, [SourceRef("Bank statement", 1), SourceRef("Bank statement", True)])
