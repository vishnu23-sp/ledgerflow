import asyncio
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.intent import Plan
from ledgerflow.agents.llm import GroqPlanner, LLMSettings, PlanningError
from ledgerflow.agents.memory import ConversationStore
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import Reports
from test_agent_workflow import call, month
from test_finance_sales import DATABASE, WORKBOOK
from test_report_generation import extract
from test_telegram_integration import Router, application, send, voice  # noqa: F401
from test_telegram_pdf_reports import DocumentTelegram


@pytest.fixture(scope="module")
def registry():
    return ToolRegistry(DATABASE, WORKBOOK)


@pytest.mark.parametrize(("question", "operations", "anchors"), [
    ("Compare October and November sales, and check October Swiggy payouts",
     (call("sales", period=month(11), baseline=month(10)), call("aggregator", period=month(10), platforms=["swiggy"])),
     ("1,63,75,119.00", "Aggregator payouts!")),
    ("November outlet rankings and October cash and UPI differences",
     (call("outlets", period=month(11)), call("tender_variance", period=month(10))),
     ("24,01,319.00", "Cash-UPI variance!")),
    ("Show unpaid supplier balances beside the latest statement balance",
     (call("payables", view="outstanding_vendors"), call("bank")), ("42,11,215.50", "1,91,65,031.95")),
    ("Show ageing and project scheduled cash for seven days",
     (call("ageing", view="buckets"), call("cash_flow", scenario="scheduled", days=7)),
     ("18,60,082.70", "1,95,40,992.84")),
    ("Run workbook controls and look up Summary row 3",
     (call("verify"), call("source", references=[{"worksheet": "Summary", "row": 3}])),
     ("Checks matched - 36", "Summary")),
])
def test_pairwise_matrix_and_text_pdf_fact_parity(registry, question, operations, anchors):
    agent = FinancialAgent(Router({question: operations}), registry)
    plain = agent.ask(question)
    document = agent.ask(question, document=True)
    assert plain.evidence_verified and document.evidence_verified
    assert document.tools == plain.tools == tuple(operation["tool"] for operation in operations)
    assert document.tool_calls == len(operations)
    for visible, full in zip(plain.answer.sections, document.answer.sections, strict=True):
        assert set(visible.facts) <= set(full.facts)
        assert (visible.start, visible.end, visible.filters) == (full.start, full.end, full.filters)
        assert set(visible.evidence) <= set(full.evidence)
    body = extract(Reports(registry).make(document.answer, document.calls, question).pdf)[0]
    assert all(anchor in body for anchor in anchors)


def test_dependencies_dedup_and_multiple_periods(registry):
    question = "October sales at Whitefield, November bank activity and September ageing, with a separate evidence lookup"
    operations = (
        {**call("source", references=[]), "depends_on": ["sales_alias", "bank"]},
        {**call("sales", period=month(10), outlets=["Whitefield"]), "operation_id": "sales"},
        {**call("sales", period=month(10), outlets=["Whitefield"]), "operation_id": "sales_alias"},
        {**call("bank", period=month(11)), "operation_id": "bank"},
        call("ageing", period=month(9)),
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question, document=True)
    assert turn.evidence_verified and turn.tool_calls == 4
    assert turn.tools == ("sales", "bank", "ageing", "source")
    sales, bank, ageing, evidence = turn.answer.sections
    assert (sales.start, bank.start, ageing.start) == (date(2026, 10, 1), date(2026, 11, 1), date(2026, 9, 1))
    assert dict(sales.filters)["outlets"] == ("Whitefield",)
    assert set(evidence.evidence) <= set(sales.evidence + bank.evidence)
    assert evidence.evidence


def test_clause_date_does_not_filter_independent_snapshot(registry):
    question = "September net sales, overdue invoice balances, and workbook control verification"
    operations = (
        {**call("sales", period=month(9)), "objective": "September net sales"},
        {**call("ageing", period=month(9)), "objective": "overdue invoice balances"},
        {**call("verify"), "objective": "workbook control verification"},
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question)
    assert turn.evidence_verified and turn.tool_calls == 3
    assert turn.answer.sections[0].start == date(2026, 9, 1)
    assert turn.calls[1].arguments.period is None
    assert "18,60,082.70" in extract(Reports(registry).make(
        Reports(registry).expand(turn.answer, turn.calls, question), turn.calls, question,
    ).pdf)[0]


def test_explicit_comparison_joins_equivalent_period_queries(registry):
    question = "Compare October and November net sales plus October Zomato payout reconciliation"
    operations = (call("sales", period=month(10), group="month"), call("sales", period=month(11), group="month"),
                  call("aggregator", period=month(10), platforms=["zomato"]))
    turn = FinancialAgent(Router({question: operations}), registry).ask(question)
    assert turn.evidence_verified and turn.tool_calls == 2
    assert turn.tools == ("sales", "aggregator")
    assert turn.answer.sections[0].start == date(2026, 11, 1)
    assert turn.answer.sections[0].baseline_start == date(2026, 10, 1)
    assert any(fact.label == "Net sales change" and fact.value == -1786768 for fact in turn.answer.sections[0].facts)


@pytest.mark.parametrize("dependencies", [("other",), ("first",)])
def test_unknown_and_circular_dependencies_never_execute(registry, dependencies):
    question = "Show sales and its supporting evidence"
    operations = ({**call("sales"), "operation_id": "first", "depends_on": dependencies},)
    turn = FinancialAgent(Router({question: operations}), registry).ask(question)
    assert turn.tool_calls == 0 and turn.error_category == "dependencies"


def test_partial_result_skips_failed_dependency_and_preserves_other_operation(registry):
    question = "Check December 2025 sales with citations and report the closing bank balance"
    operations = (
        {**call("sales", period=month(12, 2025)), "operation_id": "sales"},
        {**call("source"), "depends_on": ["sales"]},
        call("bank"),
    )
    turn = FinancialAgent(Router({question: operations}), registry).ask(question, document=True)
    assert turn.tool_calls == 2 and turn.answer.status == "partial" and not turn.evidence_verified
    assert turn.tools == ("bank",)
    assert "sales" in turn.answer.message and "source" in turn.answer.message
    with pytest.raises(ValueError, match="verified financial answer"):
        Reports(registry).make(turn.answer, turn.calls, question)


def test_detailed_and_audit_sales_scope(registry):
    question = "Whitefield sales from 2026-10-05 to 2026-10-19"
    period = {"kind": "dates", "start": "2026-10-05", "end": "2026-10-19"}
    agent = FinancialAgent(Router({question: (call("sales", period=period, outlets=["Whitefield"]),)}), registry)
    executive, detailed, audit = (agent.ask(question, document=True, document_mode=mode)
                                  for mode in ("executive", "detailed", "audit"))
    assert all(turn.evidence_verified for turn in (executive, detailed, audit))
    head, detail, raw = (turn.answer.sections[0] for turn in (executive, detailed, audit))
    assert set(head.facts) < set(detail.facts)
    assert {row.document_role for row in detail.rows} == {"Daily sales", "Sales by channel"}
    assert len(raw.rows) == raw.record_count and all(row.evidence for row in raw.rows)
    pdf = Reports(registry).make(detailed.answer, detailed.calls, question, "detailed")
    assert {"Daily sales", "Sales by channel"} <= {chart.title for chart in pdf.content.sections[0].charts}
    content = extract(pdf.pdf)[0]
    assert "Orders" in content and "Average order value" in content
    assert "Calendar weeks begin" not in content


def test_explicit_multi_section_follow_up_uses_verified_scopes(registry, tmp_path):
    question = "October sales at Whitefield alongside October bank activity"
    operations = (call("sales", period=month(10), outlets=["Whitefield"]), call("bank", period=month(10)))
    router = Router({question: operations})
    memory = ConversationStore(tmp_path / "session.sqlite3")
    session = memory.create()
    agent = FinancialAgent(router, registry, memory=memory)
    assert agent.ask(question, session=session).evidence_verified
    result = agent.ask("Redo both sections for November", session=session)
    assert result.evidence_verified and result.usage.requests == 0
    assert all(section.start == date(2026, 11, 1) for section in result.answer.sections)
    assert dict(result.answer.sections[0].filters)["outlets"] == ("Whitefield",)


def test_strict_schema_rejection_supplies_bounded_repair_diagnostic(registry):
    request = httpx.Request("POST", "https://api.groq.com/test")
    failure = BadRequestError("invalid", response=httpx.Response(400, request=request),
                              body={"error": {"code": "json_validate_failed"}})
    complete = Mock(side_effect=failure)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    planner = GroqPlanner(LLMSettings(_env_file=None, GROQ_API_KEY="fake"), client=client)
    planner.tool_names = tuple(registry.definitions)
    with pytest.raises(PlanningError, match="invalid_plan") as caught:
        planner.generate("Plan this request", "several financial sections", Plan)
    assert caught.value.issues and complete.call_count == 1
    schema = complete.call_args.kwargs["response_format"]["json_schema"]
    assert schema["strict"] and len(schema["schema"]["properties"]["calls"]["items"]["properties"]["tool"]["enum"]) == 10


def test_voice_combined_pdf_and_failed_latest_export(application):
    spoken = "Create a PDF report on October sales and the closing bank balance."
    first = parse_report_request(spoken).question
    failed_text = "Create a PDF report on December 2025 sales and the closing bank balance."
    failed = parse_report_request(failed_text).question
    router = Router({first: (call("sales", period=month(10)), call("bank")),
                     failed: (call("sales", period=month(12, 2025)), call("bank"))})
    audio = SimpleNamespace(text=spoken, segments=[{"avg_logprob": -0.2, "no_speech_prob": 0.1}])

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram(), audio=audio)
        async with app:
            await app.start()
            try:
                await send(app, handlers, 720, voice=voice(), user=201)
                assert len(transport.documents) == 1
                body = extract(transport.documents[0][2])[0]
                assert "1,63,75,119.00" in body and "1,91,65,031.95" in body
                await send(app, handlers, 721, text=failed_text, user=201)
                assert any("Only part of this request could be verified" in message for _, message in transport.sent)
                await send(app, handlers, 722, text="/report", user=201)
                assert len(transport.documents) == 1
                assert "No verified report exists for your latest question" in transport.sent[-1][1]
            finally:
                await app.stop()

    asyncio.run(run())
