import asyncio
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pymupdf
import pytest

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.followups import fill_clarification
from ledgerflow.agents.llm import GroqPlanner, LLMSettings, PlanningError, Usage
from ledgerflow.agents.intent import Plan
from ledgerflow.agents.memory import ConversationStore
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.finance.common import open_finance
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import ReportError, Reports
from ledgerflow.telegram.input import normalize_voice
from test_agent_workflow import call, month
from test_finance_sales import DATABASE, WORKBOOK, source_sales
from test_report_generation import extract
from test_telegram_integration import Router, application, send, update, voice
from test_telegram_pdf_reports import DocumentTelegram


def test_invalid_groq_root_is_repaired_once_with_schema_diagnostics():
    queries = []

    def completion(**kwargs):
        queries.append(kwargs["messages"])
        content = '[]' if len(queries) == 1 else (
            '{"intent":"financial","calls":[{"tool":"sales","arguments":{"period":"2026-11","baseline":"2026-10"}}]}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=25))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=completion)))
    agent = FinancialAgent(GroqPlanner(LLMSettings(GROQ_API_KEY="test", _env_file=None), client=client),
                           ToolRegistry(DATABASE, WORKBOOK))
    turn = agent.ask("Compare October and November sales.")
    assert turn.evidence_verified and turn.tool_calls == 1 and turn.usage.requests == 2
    assert turn.usage.input_tokens == 200 and "root (model_type)" in queries[1][0]["content"]
    assert {fact.label: fact.value for fact in turn.answer.sections[0].facts}["Net sales change"] == Decimal("-1786768")


def test_nonexecuting_reason_can_be_recovered_without_another_model_call():
    class Clarifier:
        def generate(self, _instructions, question, _schema):
            return Plan.model_validate({"intent": "clarify", "reason": "Which date should be used?"}), Usage(1, 0)

    turn = FinancialAgent(Clarifier(), ToolRegistry(DATABASE, WORKBOOK)).ask(
        "Should the marketplace receipts use the sales date or the bank posting date?"
    )
    assert turn.answer.status == "clarification" and turn.error_category == "date_basis"
    assert turn.usage.requests == 0 and turn.tool_calls == 0
    assert fill_clarification("Show October payouts by sales date or the payout date?", "date_basis", "Use payout date") == (
        "Show October payouts by payout date?"
    )
    ambiguous = FinancialAgent(Clarifier(), ToolRegistry(DATABASE, WORKBOOK)).ask("What is the right financial measure here?")
    assert ambiguous.answer.status == "clarification" and ambiguous.usage.requests == 1


def test_named_month_scope_and_baseline_mismatch_are_detected():
    question = "Net sales for October against September."
    registry = ToolRegistry(DATABASE, WORKBOOK)
    router = Router({question: (call("sales", period=month(11), baseline=month(9)),)})
    turn = FinancialAgent(router, registry).ask(question)
    assert turn.evidence_verified
    result, = turn.answer.sections
    assert result.start == date(2026, 10, 1) and result.baseline_start == date(2026, 9, 1)
    proposed = tuple((call.tool, call.arguments) for call in turn.calls)
    wrong_baseline = result.model_copy(update={"baseline_start": date(2026, 10, 1)})
    assert not registry.validate_result_scope(proposed, (wrong_baseline,))


def test_planner_recovers_misplaced_envelope_without_discarding_a_financial_call():
    operation = {"tool": "sales", "arguments": {"period": "2026-09"}}
    restored = Plan.model_validate({"intent": "financial", "calls": [operation, "reason", ":null", "include_evidence", ":true"]})
    assert restored.include_evidence and len(restored.calls) == 1 and restored.calls[0].tool == "sales"
    with pytest.raises(ValueError):
        Plan.model_validate({"intent": "financial", "calls": [operation, "reason", ":null", "unknown financial operation"]})


def test_clear_user_month_repairs_only_an_invalid_period_shape():
    question = "Report net sales for September."
    router = Router({question: (call("sales", period=["September"]),)})
    turn = FinancialAgent(router, ToolRegistry(DATABASE, WORKBOOK)).ask(question)
    assert turn.evidence_verified and turn.answer.sections[0].start == date(2026, 9, 1)


def test_bank_scope_verification_preserves_account_redaction():
    with open_finance(DATABASE) as data:
        account, = data.query("""
            SELECT account_id FROM ledgerflow.fact_bank_transaction
            WHERE workbook_id = ? AND account_id IS NOT NULL LIMIT 1
        """)[0]
    registry = ToolRegistry(DATABASE, WORKBOOK)
    args = registry.prepare("bank", {"account": str(account)})
    result = registry.invoke("bank", args.model_dump())
    assert result.status == "ok" and "account" not in dict(result.filters)
    assert registry.validate_result_scope((("bank", args),), (result,))
    assert not registry.validate_result_scope((("bank", args),), (result.model_copy(update={"account_scope": None}),))


@pytest.mark.parametrize(("utterance", "query"), [
    ("Compare October and November sales and send me a PDF.", "Compare October and November sales"),
    ("Compare September and November sales and send it as a PDF file.", "Compare September and November sales"),
    ("Give me October sales in a PDF file", "October sales"),
])
def test_financial_query_survives_document_suffix(utterance, query):
    request = parse_report_request(utterance)
    assert request and request.question == query


def test_latest_failure_blocks_export_after_transport_error_and_restart(application):
    initial = "Generate a September sales PDF."
    comparison = "Compare October and November sales."
    pdf = "Compare October and November sales and send me a PDF."
    plans = {"September sales": (call("sales", period=month(9)),),
             comparison: (call("sales", period=month(11), baseline=month(10)),),
             comparison.rstrip("."): PlanningError("invalid_plan", Usage(1, 5))}
    router = Router(plans)

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        async with app:
            await app.start()
            await send(app, handlers, 901, text=initial)
            await send(app, handlers, 902, text=pdf)
            transport.timeout_once = True
            await send(app, handlers, 903, text=comparison)
            assert any("could not confirm delivery" in text for _, text in transport.sent)
            await send(app, handlers, 904, text="/report")
            assert len(transport.documents) == 1
            assert "latest question" in transport.sent[-1][1]
            await app.stop()
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        async with app:
            await app.start()
            await send(app, handlers, 905, text="/report")
            assert not transport.documents
            await send(app, handlers, 906, text="/report previous")
            assert "₹1,45,78,649.00" in extract(transport.documents[0][2])[0]
            assert "Earlier verified answer" in transport.documents[0][3]
            await send(app, handlers, 907, text=comparison)
            await send(app, handlers, 908, text="/report")
            body, _ = extract(transport.documents[-1][2])
            assert all(value in body for value in ("₹1,63,75,119.00", "₹1,45,88,351.00", "₹17,86,768.00", "10.91%"))
            assert "September" not in transport.documents[-1][3]
            await app.stop()

    asyncio.run(run())


def test_queued_export_waits_and_two_requests_keep_their_periods(application):
    first = "September sales"
    second = "November sales"
    entered, resume = Event(), Event()

    class BlockingRouter(Router):
        def generate(self, instructions, question, schema):
            if question == first:
                entered.set()
                assert resume.wait(10)
            return super().generate(instructions, question, schema)

    router = BlockingRouter({first: (call("sales", period=month(9)),), second: (call("sales", period=month(11)),)})

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        async with app:
            await app.start()
            await app.process_update(update(app, 910, text="Generate a PDF report on September sales"))
            assert await asyncio.to_thread(entered.wait, 10)
            await app.process_update(update(app, 911, text="/report"))
            await app.process_update(update(app, 912, text="Generate a PDF report on November sales"))
            assert not transport.documents
            resume.set()
            await handlers.users[201].runner
            assert len(transport.documents) == 2
            assert "September" in transport.documents[0][3] and "November" in transport.documents[1][3]
            assert any("still processing" in message for _, message in transport.sent)
            assert router.questions == [first, second]
            await app.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("start", "end", "outlet", "metric", "column", "delivery"), [
    (10, 18, "Koramangala", "net_sales", "Net sales", "executive"),
    (10, 18, "Koramangala", "net_sales", "Net sales", "text"),
    (11, 19, "Koramangala", "net_sales", "Net sales", "detailed"),
    (10, 18, "Indiranagar", "gross_sales", "Gross sales", "audit"),
    (10, 18, "Indiranagar", "orders", "Orders", "executive"),
])
def test_holdout_scope_and_metric_against_workbook_without_demo_paths(tmp_path, monkeypatch, source_sales,
                                                                  start, end, outlet, metric, column, delivery):
    import os

    monkeypatch.chdir(tmp_path)
    assert all(not Path(directory).exists() for directory in ("outputs/report-samples", "outputs/report-remediation-final"))
    question = f"Show {column} at {outlet} from September {start} through September {end}."
    router = Router({question: (call("sales", metric=metric, period=month(9), outlets=[outlet]),)})
    registry = ToolRegistry(DATABASE, WORKBOOK)
    request_id = str(uuid4())
    turn = FinancialAgent(router, registry).ask(question, request_id=request_id, document=delivery != "text",
                                                document_mode=delivery if delivery != "text" else None)
    assert turn.evidence_verified and turn.tools == ("sales",) and turn.request_id == request_id
    first, last = date(2026, 9, start), date(2026, 9, end)
    expected = sum((Decimal(str(row[column])) for row in source_sales if row["Date"] and first <= row["Date"].date() <= last
                    and row["Outlet"] == outlet), Decimal(0)).quantize(Decimal("0.01"))
    result, = turn.answer.sections
    assert (result.start, result.end) == (first, last) and dict(result.filters)["outlets"] == (outlet,)
    assert result.facts[0].value == expected and expected > 0
    assert all(ref.worksheet == "Daily sales" for ref in result.evidence)
    if delivery != "text":
        service = Reports(registry)
        artifact = service.make(turn.answer, turn.calls, question, delivery, source_request_id=request_id)
        with pymupdf.open(stream=artifact.pdf, filetype="pdf") as pdf:
            assert pdf.metadata["keywords"] == request_id
        assert len(sha256(artifact.pdf).hexdigest()) == 64
        assert artifact.content.period.start == first and artifact.content.period.end == last
        tampered = turn.answer.model_copy(update={"sections": (result.model_copy(update={"start": date(2026, 9, 1)}),)})
        with pytest.raises(ReportError):
            service.make(tampered, turn.calls, question)


def test_voice_self_correction_uses_the_shared_pdf_path(application):
    spoken = "Um, show sales in September. Sorry, I mean generate a PDF report on October sales."
    transcript = SimpleNamespace(text=spoken, segments=[{"avg_logprob": -.2, "no_speech_prob": .1}])
    router = Router({"October sales": (call("sales", period=month(10)),)})
    assert normalize_voice("Show October sales, sorry, I mean 42").issue == "ambiguous_correction"

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram(), audio=transcript)
        async with app:
            await app.start()
            await send(app, handlers, 920, voice=voice())
            assert "₹1,63,75,119.00" in extract(transport.documents[0][2])[0]
            assert router.questions == ["October sales"]
            await app.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("topic", "query", "arguments", "expected"), [
    ("outlets", "Rank September restaurant sales by revenue", {"period": month(9)}, "September"),
    ("aggregator", "Reconcile September Swiggy settlements by payout date", {"period": month(9), "platforms": ["swiggy"]}, "Swiggy"),
    ("payables", "List all open supplier balances", {"view": "outstanding_vendors"}, "42,11,215.50"),
    ("ageing", "Break down overdue invoices by age", {"view": "buckets"}, "overdue"),
    ("bank", "Show the closing bank balance and transactions", {}, "1,91,65,031.95"),
    ("tender_variance", "Review cash and UPI variance by outlet", {"by_outlet": True}, "12,370.00"),
    ("cash_flow", "Project seven days of scheduled cash movement", {"scenario": "scheduled", "days": 7}, "1,95,40,992.84"),
    ("verify", "Cross-check the workbook controls", {}, "36"),
    ("source", "Trace workbook evidence to Summary row 3", {"references": [{"worksheet": "Summary", "row": 3}]}, "Summary"),
])
def test_cross_domain_exports_bind_verified_payload(topic, query, arguments, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registry = ToolRegistry(DATABASE, WORKBOOK)
    mode = "executive" if topic in {"outlets", "bank", "verify", "source", "cash_flow"} else "detailed"
    engine = FinancialAgent(Router({query: (call(topic, **arguments),)}), registry)
    turn = engine.ask(query, document=True, document_mode=mode)
    assert turn.evidence_verified and turn.tool_calls == 1
    artifact = Reports(registry).make(turn.answer, turn.calls, query, mode, source_request_id=turn.request_id)
    body, pages = extract(artifact.pdf)
    assert expected.casefold() in body.casefold() and pages > 0
    assert artifact.content.sections[0].capability == topic and registry.validate_sources(turn.answer.sections)


def test_restore_manual_scenario_without_new_planning(tmp_path):
    query = "Simulate a 25.50 outflow on 2026-12-01."
    registry = ToolRegistry(DATABASE, WORKBOOK)
    memory = ConversationStore(tmp_path / "session.sqlite3")
    session = memory.create()
    router = Router({query: (call("cash_flow", scenario="manual", events=[{
        "day": "2026-12-01", "direction": "outflow", "amount": "25.50",
    }]),)})
    original = FinancialAgent(router, registry, memory=memory).ask(query, session=session)
    assert original.evidence_verified
    restored = FinancialAgent(Router({}), registry, memory=ConversationStore(memory.path)).ask(
        "Export the verified financial answer.", session=session, document=True, replay_document=True
    )
    assert restored.evidence_verified and restored.usage.requests == 0
    assert set(original.answer.sections[0].facts) <= set(restored.answer.sections[0].facts)


def test_followups_replace_metric_entity_and_relative_period_through_validated_scope(tmp_path):
    initial = "Show October net sales at Koramangala."
    router = Router({initial: (call("sales", period=month(10), outlets=["Koramangala"]),)})
    registry = ToolRegistry(DATABASE, WORKBOOK)
    memory = ConversationStore(tmp_path / "memory.sqlite3")
    session = memory.create()
    engine = FinancialAgent(router, registry, memory=memory)
    assert engine.ask(initial, session=session).evidence_verified
    turn = engine.ask("How about gross sales?", session=session)
    assert turn.evidence_verified and turn.calls[0].arguments.metric == "gross_sales"
    assert turn.answer.sections[0].start == date(2026, 10, 1)
    turn = engine.ask("Same for outlet Indiranagar instead.", session=session)
    assert turn.evidence_verified and dict(turn.answer.sections[0].filters)["outlets"] == ("Indiranagar",)
    turn = engine.ask("What about last month?", session=session)
    assert turn.evidence_verified and turn.answer.sections[0].start == date(2026, 11, 1)
    assert turn.calls[0].arguments.metric == "gross_sales"
    assert router.questions == [initial]
