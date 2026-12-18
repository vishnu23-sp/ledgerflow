import asyncio
import json
import logging
import sys

from ledgerflow.reports import service
from ledgerflow.telegram.handlers import _exception_trace
from test_agent_workflow import call, month
from test_report_generation import extract, generate_case, reporting  # noqa: F401
from test_telegram_integration import Router, application, send  # noqa: F401
from test_telegram_pdf_reports import DocumentTelegram


def test_legacy_report_section_renders_with_verified_assumptions(reporting):
    _, artifact = generate_case(reporting, "Create a PDF report on October sales.",
                                call("sales", period=month(10)))
    section, = artifact.content.sections
    assert not section.charts and section.result.assumptions
    legacy = section.model_copy()
    del legacy.__dict__["assumptions"]
    report = artifact.content.model_copy(update={"sections": (legacy,)})

    body, pages = extract(service.render_pdf(report, ()))
    assert pages >= 1
    assert "1,63,75,119.00" in body and "Assumptions and limitations" in body
    assert "Revenue and average order value use POS net sales." in body


def test_service_initializes_the_renderer_as_part_of_its_import():
    assert service.render_pdf is sys.modules["ledgerflow.reports.pdf"].render_pdf


def test_rendered_pdf_failure_identifies_stage_and_preserves_delivery_state(application, caplog):
    question = "October sales"
    router = Router({question: (call("sales", period=month(10)),)})
    caplog.set_level(logging.INFO, logger="ledgerflow.telegram.handlers")

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        handlers.reports.settings = handlers.reports.settings.model_copy(update={"max_bytes": 1024})
        async with app:
            await app.start()
            try:
                await send(app, handlers, 790, text="Generate a PDF report on October sales.", user=201)
                assert not transport.documents
                assert any("exceeds the document size limit" in message for _, message in transport.sent)
                entry, = [record for record in caplog.records if record.msg == "Telegram PDF %s"]
                payload = json.loads(entry.args[0])
                assert payload["stage"] == "pdf_validation" and payload["upload_ms"] is None
                assert payload["status"] == "report_failed" and payload["request_id"]
                assert payload["traceback"][0]["exception"] == "ReportError"
                assert any(frame["file"] == "service.py" and frame["function"] == "make"
                           and frame["line"] > 0 for frame in payload["traceback"][0]["frames"])
                assert "exceeds the document size limit" not in entry.args[0]
            finally:
                await app.stop()

    asyncio.run(run())


def test_exception_trace_keeps_chained_frames_without_private_messages():
    try:
        try:
            raise ValueError("private workbook cell")
        except ValueError as issue:
            raise RuntimeError("secret token and URL") from issue
    except RuntimeError as failure:
        trace = _exception_trace(failure)
    assert [part["exception"] for part in trace] == ["RuntimeError", "ValueError"]
    assert all(part["frames"] for part in trace)
    logged = json.dumps(trace)
    assert "private workbook cell" not in logged and "secret token and URL" not in logged
