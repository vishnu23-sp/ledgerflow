from datetime import date

import pytest

from ledgerflow.agents.contracts import Period, ReportingContext
from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import Reports
from test_agent_workflow import call, month
from test_finance_sales import DATABASE, WORKBOOK
from test_report_generation import extract
from test_telegram_integration import Router


@pytest.fixture(scope="module")
def registry():
    return ToolRegistry(DATABASE, WORKBOOK)


@pytest.mark.parametrize(("label", "first", "last"), [
    ("today", "2026-12-01", "2026-12-01"),
    ("yesterday", "2026-11-30", "2026-11-30"),
    ("this week", "2026-11-30", "2026-12-06"),
    ("last week", "2026-11-23", "2026-11-29"),
    ("this month", "2026-12-01", "2026-12-31"),
    ("last month", "2026-11-01", "2026-11-30"),
    ("next seven days", "2026-12-01", "2026-12-07"),
])
def test_relative_window(label, first, last):
    context = ReportingContext(start=date(2026, 9, 1), cutoff=date(2026, 11, 30))
    period, notes = Period.model_validate(label).resolve(context)
    assert (period.start.isoformat(), period.end.isoformat()) == (first, last)
    assert notes


def test_report_intent_and_independent_channel_comparison(registry):
    original = "Compare Zomato and Swiggy net sales last month. Also show the closing bank balance. Attach this as a PDF, please."
    request = parse_report_request(original)
    assert request and request.mode == "new"
    operations = (
        {**call("sales", period=month(11), platforms=["zomato", "swiggy"], group="platform"),
         "objective": "Compare Zomato and Swiggy net sales last month"},
        {**call("bank", period=month(11)), "objective": "show the closing bank balance"},
    )
    agent = FinancialAgent(Router({request.question: operations}), registry)
    turn = agent.ask(request.question, document=True, document_mode=request.presentation, original_question=original)
    assert turn.evidence_verified and turn.tools == ("sales", "bank")
    assert turn.request.original == original and turn.request.format == "pdf"
    assert {row.label.casefold() for row in turn.answer.sections[0].rows} == {"swiggy", "zomato"}
    assert turn.calls[1].arguments.period is None
    body = extract(Reports(registry).make(turn.answer, turn.calls, request.question).pdf)[0]
    assert "1,91,65,031.95" in body and "Swiggy" in body and "Zomato" in body


def test_scope_horizon_and_evidence_stay_on_their_sections(registry):
    question = "Yesterday's net sales and scheduled cash flow for the next seven days, with supporting evidence"
    operations = (
        {**call("sales", period=month(11)), "objective": "Yesterday's net sales"},
        {**call("cash_flow", scenario="scheduled", days=7, end="last_month"),
         "objective": "scheduled cash flow for the next seven days"},
        call("source", references=[{"worksheet": "Summary", "row": 3}]),
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question, document=True)
    assert turn.evidence_verified and turn.tools == ("sales", "cash_flow") and turn.answer.show_evidence
    sales, cash = turn.answer.sections
    assert (sales.start, sales.end) == (date(2026, 11, 30), date(2026, 11, 30))
    assert (cash.start, cash.end) == (date(2026, 12, 1), date(2026, 12, 7))
    assert all(ref.worksheet != "Summary" for ref in sales.evidence)
    assert "1,95,40,992.84" in extract(Reports(registry).make(turn.answer, turn.calls, question).pdf)[0]


def test_calendar_week_cash_forecast_is_resolved_and_exported(registry):
    question = ("How much cash will remain if we pay all overdue vendors this week? "
                "Include expected receipts, scheduled payments and the projected closing balance in a PDF.")
    request = parse_report_request(question)
    assert request and request.mode == "new"
    planner = Router({request.question: (call("cash_flow", scenario="scheduled_and_overdue", days=7),)})

    turn = FinancialAgent(planner, registry).ask(
        request.question, document=True, document_mode="detailed", original_question=question,
    )

    assert turn.evidence_verified and turn.answer.status == "answered"
    assert turn.calls[0].arguments.end == date(2026, 12, 6)
    section, = turn.answer.sections
    assert (section.start, section.end) == (date(2026, 12, 1), date(2026, 12, 6))
    pdf = Reports(registry).make(turn.answer, turn.calls, request.question, "detailed").pdf
    assert pdf.startswith(b"%PDF-")
    assert "scheduled cash flow" in extract(pdf)[0].casefold()


@pytest.mark.parametrize(("relative", "end", "days"), [
    ("today", date(2026, 12, 1), None),
    ("this week", date(2026, 12, 6), None),
    ("this month", date(2026, 12, 31), None),
    ("next seven days", None, 7),
])
def test_future_relative_periods_map_to_cash_forecast_horizons(registry, relative, end, days):
    question = f"Show scheduled cash flow for {relative}."
    planner = Router({question: (call("cash_flow", scenario="scheduled", days=7),)})

    turn = FinancialAgent(planner, registry).ask(question)

    assert turn.evidence_verified
    assert turn.calls[0].arguments.end == end
    assert turn.calls[0].arguments.days == days


def test_historical_relative_period_is_not_used_as_a_cash_forecast(registry):
    question = "Show scheduled cash flow for last week."
    planner = Router({question: (call("cash_flow", scenario="scheduled", days=7),)})

    turn = FinancialAgent(planner, registry).ask(question)

    assert turn.answer.status == "clarification"
    assert turn.error_category == "dates"
    assert turn.tool_calls == 0


def test_dependent_ranked_outlet_uses_verified_scope(registry):
    question = "Rank outlets by November net sales and show September gross sales for the outlet that ranked first"
    operations = (
        {**call("sales", period=month(9), metric="gross_sales",
                outlets={"$from": "rank", "select": "first_outlet"}), "operation_id": "follow"},
        {**call("outlets", period=month(11), metric="net_sales"), "operation_id": "rank"},
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question)
    assert turn.evidence_verified and turn.tools == ("outlets", "sales")
    rank, sales = turn.answer.sections
    assert dict(sales.filters)["outlets"] == (rank.rows[0].label,)
    assert turn.calls[1].depends_on == ("rank",)
    assert sales.start == date(2026, 9, 1)
    assert any(fact.label == "Gross sales" for fact in sales.facts)


def test_incompatible_reference_keeps_partial_result_and_blocks_pdf(registry):
    question = "September bank activity and gross sales for its selected outlet"
    operations = (
        {**call("bank", period=month(9)), "operation_id": "first"},
        {**call("sales", period=month(9), metric="gross_sales",
                outlets={"$from": "first", "select": "first_outlet"}), "operation_id": "invalid"},
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question, document=True)
    assert turn.tool_calls == 1 and turn.answer.status == "partial" and turn.tools == ("bank",)
    with pytest.raises(ValueError, match="verified financial answer"):
        Reports(registry).make(turn.answer, turn.calls, question)


def test_larger_plan_deduplicates_and_retains_budget(registry):
    question = "Combine September net sales, November outlet results, bank balance, unpaid suppliers, invoice ageing and independent financial checks"
    operations = (call("sales", period=month(9)), call("outlets", period=month(11)), call("bank"),
                  call("payables"), call("ageing"), call("verify"), call("bank"))
    planner = Router({question: operations})
    turn = FinancialAgent(planner, registry).ask(question)
    assert turn.evidence_verified and turn.tool_calls == 6 and len(turn.answer.sections) == 6
    limited = FinancialAgent(planner, registry, max_tool_calls=5).ask(question)
    assert limited.error_category == "limit" and limited.tool_calls == 0


def test_missing_objective_cannot_be_exported(registry):
    question = "Show October net sales and closing bank balance"
    turn = FinancialAgent(Router({question: (call("sales", period=month(10)),)}), registry).ask(question, document=True)
    assert turn.error_category == "objectives" and turn.tool_calls == 0 and not turn.evidence_verified


def test_period_comparison_has_one_verified_section_per_outlet(registry):
    question = "Compare October and November net sales for Whitefield and Koramangala"
    operations = ({**call("sales", period=month(11), baseline=month(10)), "operation_id": "comparison"},)
    turn = FinancialAgent(Router({question: operations}), registry).ask(question)
    assert turn.evidence_verified and turn.tool_calls == 2
    sections = turn.answer.sections
    assert {dict(section.filters)["outlets"] for section in sections} == {("Whitefield",), ("Koramangala",)}
    assert all((section.start, section.baseline_start) == (date(2026, 11, 1), date(2026, 10, 1)) for section in sections)
