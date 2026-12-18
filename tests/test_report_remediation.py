from decimal import Decimal

import pymupdf
import pytest

from ledgerflow.agents.contracts import Citation
from ledgerflow.reports.evidence import compress_evidence, expand_evidence
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import ReportError
from test_agent_workflow import call, month
from test_report_generation import extract, generate_case, reporting


def test_evidence_compression_is_lossless_across_gaps_sheets_and_duplicates():
    coordinates = [Citation(worksheet=sheet, row=row) for sheet, row in
                   (("Bank statement", 10), ("Bank statement", 11), ("Bank statement", 13), ("Bank statement", 13),
                    ("Odd sheet!1", 10), ("Odd sheet!1", 15), ("Odd sheet!1", 16))]
    bank, odd = compress_evidence(reversed(coordinates))
    assert bank.tokens == ("10-11", "13") and odd.tokens == ("10", "15-16")
    assert expand_evidence((bank, odd)) == set(coordinates)


@pytest.mark.parametrize(("question", "presentation"), [
    ("Generate a bank analysis report", "executive"),
    ("Generate a detailed bank report", "detailed"),
    ("Export all 2,086 bank transactions", "audit"),
    ("Create an audit report of posted transactions", "audit"),
    ("Give me a report of all outstanding vendors", "executive"),
    ("Hey LedgerFlow, could you please generate a P. D. F. report on unpaid vendors?", "executive"),
    ("I’d like a PDF report on unpaid vendors", "executive"),
    ("Compare these periods in PDF format", "executive"),
])
def test_report_mode_is_separate_from_financial_question(question, presentation):
    parsed = parse_report_request(question)
    assert parsed.mode == "new" and parsed.presentation == presentation
    if "unpaid" in question:
        assert parsed.question == "unpaid vendors"


@pytest.mark.parametrize("text", ["What does P D F mean?", "I need instructions for a PDF reader", "Which vendors are unpaid?"])
def test_speech_aliases_do_not_turn_ordinary_questions_into_exports(text):
    assert parse_report_request(text) is None


def test_bank_audit_prints_each_unique_movement_and_validates_totals(reporting):
    question = "Export all 2,086 bank transactions"
    turn, report = generate_case(reporting, question, call("bank"))
    scope = turn.answer.sections[0]
    records = tuple(row for row in scope.rows if row.document_role == "transaction")
    assert len(records) == len({row.evidence[0] for row in records}) == 2086
    assert sum(fact.value for row in records for fact in row.facts if fact.label == "Posted credit" and fact.value is not None) == Decimal("39086438.75")
    assert sum(fact.value for row in records for fact in row.facts if fact.label == "Posted debit" and fact.value is not None) == Decimal("24421406.80")
    text, _ = extract(report.pdf)
    for ref in (row.evidence[0] for row in records):
        assert f"{ref.worksheet}!{ref.row}\n" in text
    assert "2,18,400.00" in text and "A dash marks" in text
    with pytest.raises(ReportError, match="incomplete"):
        rows = tuple(row for row in scope.rows if row is not records[0])
        changed = turn.answer.model_copy(update={"sections": (scope.model_copy(update={"rows": rows}),)})
        reporting.make(changed, turn.calls, question)


def test_default_outstanding_vendor_report_has_useful_final_page_and_invoice_citations(reporting):
    _, report = generate_case(reporting, "Give me a report of all outstanding vendors", call("payables", view="outstanding_vendors"))
    assert len(report.content.sections[0].result.rows) == 41
    for row in report.content.sections[0].result.rows:
        assert any(ref.worksheet == "Purchase invoices" for ref in row.evidence)
    with pymupdf.open(stream=report.pdf, filetype="pdf") as document:
        assert all(len(page.get_text("words")) > 10 for page in document)


def test_reported_cash_scenarios_remain_separate(reporting):
    for scenario, amount in (("scheduled", "1,95,40,992.84"), ("scheduled_and_overdue", "1,73,11,365.24"),
                             ("pay_overdue_only", "1,73,04,949.25")):
        _, report = generate_case(reporting, "Generate a cash-flow projection report", call("cash_flow", scenario=scenario))
        text, _ = extract(report.pdf)
        assert amount in text and "Net cash movement" in text
        if scenario == "scheduled":
            assert "previously" in text or "due before the scenario start" in text
            assert "Opening balance and supporting controls" in text
            assert "vertical scale" in text
        if scenario == "pay_overdue_only":
            assert "Immediate payment-only scenario" in text
            assert not report.content.sections[0].charts


def test_detailed_payouts_use_verified_deduction_waterfall_and_separate_dates(reporting):
    question = "Create a detailed report on October Zomato payouts and whether they match sales"
    _, report = generate_case(reporting, question, call("aggregator", platforms=["zomato"], period=month(10), view="sales_and_paid"))
    section = report.content.sections[0]
    facts = {fact.label: fact.value for fact in section.result.facts}
    assert facts["Expected minus matched credits for payout-date settlements"] == Decimal("120126.12")
    bars = next(chart for chart in section.charts if chart.kind == "bars")
    assert tuple(series.values[0] for series in bars.series) == (Decimal("2420192.77"), Decimal("2300066.65"))
    for chart in section.charts:
        if chart.kind == "waterfall":
            assert sum(chart.series[0].values[:-1]) == chart.series[0].values[-1]
    text, _ = extract(report.pdf)
    assert "POS sales use transaction dates" in text and "Receipt Δ" in text and "1,200.00" in text
