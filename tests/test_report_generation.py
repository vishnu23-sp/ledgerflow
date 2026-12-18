from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import pytest
from pydantic import ValidationError

from ledgerflow.agents.answer import Answer
from ledgerflow.agents.contracts import Citation, Fact, ResultRow
from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.tools import ToolRegistry, VendorArgs
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.models import Chart, ChartSeries, Dates
from ledgerflow.reports.service import ReportError, ReportSettings, Reports
from test_agent_workflow import call, month
from test_finance_sales import DATABASE, WORKBOOK
from test_telegram_integration import Router


CASES = (
    ("Create a report on October Zomato payouts and whether they match sales",
     call("aggregator", platforms=["zomato"], period=month(10), view="sales_and_paid"), "23,00,066.65", "Aggregator payouts!", 1),
    ("Give me a report of unpaid vendors", call("payables", view="outstanding_vendors"), "42,11,215.50", "Purchase invoices!", 1),
    ("Generate an ageing report", call("ageing", view="buckets"), "18,60,082.70", "Purchase invoices!", 1),
    ("Create a November outlet performance report", call("outlets", period=month(11)), "24,01,319.00", "Daily sales!", 1),
    ("Compare October and November sales and export a PDF", call("sales", period=month(11), baseline=month(10)),
     "1,45,88,351.00", "Daily sales!", 1),
    ("Report on posted bank transactions", call("bank"), "1,91,65,031.95", "Bank statement!", 1),
    ("Make a report of cash and UPI discrepancies", call("tender_variance"), "12,370.00", "Cash-UPI variance!", 1),
    ("Generate a seven-day cash-flow projection report", call("cash_flow", scenario="scheduled", days=7),
     "1,95,40,992.84", "Purchase invoices!", 1),
)


@pytest.fixture(scope="module")
def reporting():
    return Reports(ToolRegistry(DATABASE, WORKBOOK), ReportSettings(_env_file=None))


def extract(pdf):
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        return "\n".join(page.get_text() for page in document), len(document)


def generate_case(reporting, question, proposed):
    request = parse_report_request(question)
    query = request.question if request and request.mode == "new" else question
    router = Router({query: (proposed,)})
    turn = FinancialAgent(router, reporting.registry).ask(query, document=True,
                                                          document_mode=request.presentation if request else None)
    assert turn.evidence_verified, turn.answer.message
    return turn, reporting.make(turn.answer, turn.calls, question)


@pytest.mark.parametrize(("question", "proposed", "amount", "evidence", "charts"), CASES)
def test_real_financial_reports(reporting, question, proposed, amount, evidence, charts):
    turn, artifact = generate_case(reporting, question, proposed)
    text, pages = extract(artifact.pdf)
    assert "₹" in text and amount in text
    assert evidence in text and "Workbook evidence appendix" in text
    assert all(name in text for name in ("Executive summary", "Verification status", "Calculation methodology", "Page 1"))
    section = artifact.content.sections[0]
    assert len(section.charts) == charts and len(section.result.evidence) == section.result.evidence_count
    assert artifact.metrics.bytes == len(artifact.pdf) and pages >= 1
    if proposed["tool"] == "payables":
        assert len(section.result.rows) == 41
        assert section.result.rows[-1].label in " ".join(text.split()) and pages > 1
    if proposed["tool"] == "bank":
        assert sum(row.document_role == "transaction" for row in section.result.rows) == 2086
        assert "Transaction-level records are available in the audit export" in text and pages < 10
    if proposed["tool"] == "aggregator":
        assert "1,18,926.12" in text and "1,200.00" in text
        assert any(finding.category == "missing evidence" for finding in section.findings)


@pytest.mark.parametrize(("text", "mode", "query"), [
    ("Generate a PDF report on October sales.", "new", "October sales"),
    ("Create a Zomato reconciliation report.", "new", "Zomato reconciliation"),
    ("Give me a report of unpaid vendors.", "new", "unpaid vendors"),
    ("Generate a cash-flow projection report", "new", "cash-flow projection"),
    ("Compare October and November sales and export a PDF", "new", "Compare October and November sales"),
    ("Zomato and Swiggy payouts for November, identify pending payments and confirmed shortfalls, and generate a detailed PDF with supporting evidence.",
     "new", "Zomato and Swiggy payouts for November, identify pending payments and confirmed shortfalls"),
    ("Create a report of unpaid vendors and then generate an audit PDF with source evidence.",
     "new", "unpaid vendors"),
    ("Compare November sales and attach it as a PDF.", "new", "Compare November sales"),
    ("Generate a report for the best-performing outlets", "new", "the best-performing outlets"),
    ("Export the previous answer as PDF", "previous", ""),
    ("Create a detailed report with supporting evidence", "previous", ""),
    ("Send me this report as a PDF", "previous", ""),
    ("Create a PDF", "clarify", ""),
])
def test_pdf_intents(text, mode, query):
    request = parse_report_request(text)
    assert (request.mode, request.question) == (mode, query)


def test_compound_report_and_suppression_of_single_value_chart(reporting):
    question = "October sales and overdue vendor bills"
    router = Router({question: (call("sales", period=month(10)), call("ageing", view="buckets"))})
    turn = FinancialAgent(router, reporting.registry).ask(question, document=True)
    artifact = reporting.make(turn.answer, turn.calls, question)
    assert not artifact.content.sections[0].charts and artifact.content.sections[1].charts
    text, _ = extract(artifact.pdf)
    assert "1,63,75,119.00" in text and "18,60,082.70" in text


def test_source_cells_and_workbook_verification_are_exportable(reporting):
    _, artifact = generate_case(reporting, "Create a workbook evidence report for Cash-UPI variance row 2",
                                call("source", references=[{"worksheet": "Cash-UPI variance", "row": 2}]))
    assert "'Cash-UPI variance'!H2" in extract(artifact.pdf)[0]
    _, artifact = generate_case(reporting, "Generate a workbook verification report", call("verify"))
    text, _ = extract(artifact.pdf)
    assert "Checks matched - 36" in text and "independently verified" in text


def test_chart_series_come_from_current_and_baseline_facts(reporting):
    _, artifact = generate_case(reporting, "Compare October and November sales and export a PDF",
                                call("sales", period=month(11), baseline=month(10)))
    chart, = artifact.content.sections[0].charts
    assert chart.series[0].values == (Decimal("16375119.00"), Decimal("14588351.00"))


def test_report_topics_receive_document_defaults_without_changing_chat_planning(reporting):
    topic = "October sales"
    router = Router({topic: (call("sales", period=month(10)),)})
    router.generate = Mock(wraps=router.generate)
    agent = FinancialAgent(router, reporting.registry)
    assert agent.ask(topic, document=True).evidence_verified
    assert agent.ask(topic).evidence_verified
    document_prompt, chat_prompt = [entry.args[0] for entry in router.generate.call_args_list]
    assert "A topic with a supported scope can be a complete request" in document_prompt
    assert "A topic with a supported scope can be a complete request" not in chat_prompt
    assert router.questions == [topic, topic]


def test_verify_rejects_changed_totals_dates_filters_charts_or_missing_evidence(reporting):
    question = "Create an ageing report"
    turn, artifact = generate_case(reporting, question, call("ageing", view="buckets"))
    report = artifact.content
    section = report.sections[0]
    series = section.charts[0].series[0].model_copy(update={"values": (Decimal(1),) + section.charts[0].series[0].values[1:]})
    invalid_chart = section.charts[0].model_copy(update={"series": (series,)})
    for changed in (
        section.model_copy(update={"charts": (invalid_chart,)}),
        section.model_copy(update={"result": section.result.model_copy(update={"filters": (("vendors", ("Other",)),)})}),
        section.model_copy(update={"result": section.result.model_copy(update={"start": datetime(2026, 1, 1).date()})}),
        section.model_copy(update={"result": section.result.model_copy(update={"facts": (Fact(label="Wrong", value=1),)})}),
        section.model_copy(update={"result": section.result.model_copy(update={"assumptions": ("Paid in full",)})}),
    ):
        with pytest.raises(ReportError):
            reporting.validate(report.model_copy(update={"sections": (changed,)}), turn.answer, turn.calls, question)
    original = turn.answer.sections[0]
    for refs in ((), (Citation(worksheet="Imaginary sheet", row=1), *original.evidence[1:])):
        mutated = turn.answer.model_copy(update={"sections": (original.model_copy(update={"evidence": refs}),)})
        with pytest.raises(ReportError):
            reporting.make(mutated, turn.calls, question)


def test_empty_unavailable_invalid_and_long_records(reporting):
    _, seed = generate_case(reporting, "Give me a report of unpaid vendors", call("payables", view="outstanding_vendors"))
    with pytest.raises(ValidationError):
        Dates(start=datetime(2026, 11, 30).date(), end=datetime(2026, 11, 1).date())
    with pytest.raises(ValidationError):
        Chart(title="Invalid", kind="bars", unit="money", currency="INR", labels=("One", "Two"),
              series=(ChartSeries(label="Wrong shape", values=(Decimal(1),)),))
    with pytest.raises(ValueError):
        reporting.make(Answer(status="unavailable"), (), "Unavailable period")
    with pytest.raises(ReportError, match="size limit"):
        manager = Reports(reporting.registry, ReportSettings(REPORT_MAX_BYTES=1024, _env_file=None))
        generate_case(manager, "Generate an ageing report", call("ageing", view="buckets"))
    result = seed.content.sections[0].result
    call_scope = (SimpleNamespace(tool="payables", arguments=VendorArgs(view="outstanding_vendors")),)
    empty = result.model_copy(update={"status": "empty", "verification": "no_records", "record_count": 0,
                                      "rows": (), "facts": (), "evidence": (), "evidence_count": 0})
    artifact = reporting.make(Answer(status="answered", sections=(empty,)), call_scope, "No matching supplier records")
    assert "No matching financial records" in extract(artifact.pdf)[0]
    label = "A very long supplier name used to check that wrapped rows stay readable across the page"
    row = ResultRow(label=label, facts=(Fact(label="Outstanding", value=Decimal("1234567890123.45")),))
    synthetic = result.model_copy(update={"rows": tuple(row for _ in range(100))})
    artifact = reporting.make(Answer(status="answered", sections=(synthetic,)), call_scope, "Validate long financial tables")
    text, pages = extract(artifact.pdf)
    assert pages >= 4 and text.count("₹12,34,56,78,90,123.45") == 100
    assert "wrapped rows stay readable" in text.replace("\n", " ")


def test_archive_is_opt_in_bounded_and_exclusive(reporting, tmp_path, monkeypatch):
    _, artifact = generate_case(reporting, "Generate an ageing report", call("ageing", view="buckets"))
    monkeypatch.chdir(tmp_path)
    assert reporting.archive(artifact) is None
    retained = Reports(reporting.registry, ReportSettings(REPORT_RETENTION_HOURS=1, _env_file=None))
    destination = retained.archive(artifact)
    assert destination.read_bytes() == artifact.pdf
    with pytest.raises(FileExistsError):
        retained.archive(artifact)
    outside = Reports(reporting.registry, ReportSettings(REPORT_RETENTION_HOURS=1, REPORT_OUTPUT_DIR=Path(".."), _env_file=None))
    with pytest.raises(ReportError):
        outside.archive(artifact)
    assert len(list(destination.parent.glob("*.pdf"))) == 1
