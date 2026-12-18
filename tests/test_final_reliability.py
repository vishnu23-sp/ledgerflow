"""Regression coverage that does not render any PDF bytes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from groq import BadRequestError

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.intent import Plan
from ledgerflow.agents.llm import GroqPlanner, LLMSettings, PlanningError, Usage
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from test_agent_workflow import call, month
from test_finance_sales import DATABASE, WORKBOOK
from test_telegram_integration import Router, application, send  # noqa: F401


def test_reconciliation_reuses_embedded_sales_with_operation_ids():
    question = "What did Swiggy pay us in October, and does it match our sales?"
    operations = (
        {**call("sales", period=month(10), channels=["swiggy"], group="channel"), "operation_id": "sales"},
        {**call("aggregator", period=month(10), platforms=["swiggy"], view="sales_and_paid"),
         "operation_id": "payout"},
    )
    agent = FinancialAgent(Router({question: operations}), ToolRegistry(DATABASE, WORKBOOK))
    turn = agent.ask(question)
    assert turn.evidence_verified and turn.tools == ("aggregator",) and turn.tool_calls == 1


def test_planner_repair_rate_limit_retains_infrastructure_category():
    class MalformedPlanner:
        def generate(self, instructions, question, schema):
            return Plan.model_validate({"intent": "financial", "calls": [call("sales", period=month(10), invalid_field=1)]}), Usage(1, 4)

        def repair(self, instructions, question, schema, issues):
            assert issues
            raise PlanningError("rate_limit", Usage(1, 5))

    turn = FinancialAgent(MalformedPlanner(), ToolRegistry(DATABASE, WORKBOOK)).ask("Show October net sales")
    assert turn.answer.status == "error" and turn.error_category == "rate_limit"
    assert "rate-limited" in turn.answer.message and turn.usage.requests == 2 and turn.tool_calls == 0


def test_provider_schema_rejection_uses_one_validated_json_recovery():
    request = httpx.Request("POST", "https://example.invalid")
    bad = BadRequestError("private", response=httpx.Response(400, request=request),
                          body={"error": {"code": "json_validate_failed"}})
    response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
        content='{"intent":"financial","calls":[{"tool":"sales","arguments":{"period":"2026-10"}}]}'))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))
    create = Mock(side_effect=(bad, response))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    settings = LLMSettings(_env_file=None, GROQ_API_KEY="test")
    planner = GroqPlanner(settings, client=client)
    turn = FinancialAgent(planner, ToolRegistry(DATABASE, WORKBOOK)).ask("What were October net sales?")
    assert turn.evidence_verified and turn.usage.requests == 2 and turn.tool_calls == 1
    assert create.call_args_list[0].kwargs["response_format"]["type"] == "json_schema"
    assert create.call_args_list[1].kwargs["response_format"] == {"type": "json_object"}


def test_verified_analysis_survives_renderer_failure_without_generating_document(application, monkeypatch):
    request = "Create a PDF of October net sales"
    question = parse_report_request(request).question
    router = Router({question: (call("sales", period=month(10)),)})

    async def run():
        app, handlers, transport, _ = application(router)
        saved = []

        def fail(answer, calls, question, mode, **kwargs):
            saved.append((answer, calls, question, kwargs["source_request_id"]))
            raise RuntimeError("Injected renderer failure before document creation")

        monkeypatch.setattr(handlers.reports, "make", fail)
        async with app:
            await app.start()
            try:
                await send(app, handlers, 850, text=request, user=201)
                assert len(saved) == 1 and "Use /report to retry" in transport.sent[-1][1]
                await send(app, handlers, 851, text="/report", user=201)
                assert len(saved) == 2 and saved[0] == saved[1]
                assert len(router.questions) == 1
                failed = "Show sales in December 2025"
                router.plans[failed] = (call("sales", period=month(12, 2025)),)
                await send(app, handlers, 852, text=failed, user=201)
                await send(app, handlers, 853, text="/report", user=201)
                assert len(saved) == 2 and "No verified report exists" in transport.sent[-1][1]
            finally:
                await app.stop()

    asyncio.run(run())
