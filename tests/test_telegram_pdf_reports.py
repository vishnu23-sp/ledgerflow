import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from telegram.error import TimedOut

from ledgerflow.reports.service import ReportError
from test_agent_workflow import call, month
from test_report_generation import extract
from test_telegram_integration import MockTelegram, Router, application, send, voice


class DocumentTelegram(MockTelegram):
    def __init__(self):
        super().__init__()
        self.documents = []
        self.fail_upload = False

    async def do_request(self, url, method, request_data=None, **timeouts):
        if not url.endswith("/sendDocument"):
            return await super().do_request(url, method, request_data, **timeouts)
        self.calls["sendDocument"] += 1
        if self.fail_upload:
            raise TimedOut("The upload outcome is unknown.")
        params = request_data.parameters
        name, data, mime = next(iter(request_data.multipart_data.values()))
        self.documents.append((params["chat_id"], name, data, params["caption"]))
        message = {"message_id": 4000 + len(self.documents), "date": 1,
                   "chat": {"id": params["chat_id"], "type": "private"},
                   "document": {"file_id": "pdf", "file_unique_id": name, "file_name": name, "mime_type": mime}}
        return 200, json.dumps({"ok": True, "result": message}).encode()


def test_text_and_voice_reports_export_and_multi_user_isolation(application):
    router = Router({"October sales": (call("sales", period=month(10)),),
                     "unpaid vendors": (call("payables", view="outstanding_vendors"),)})
    audio = SimpleNamespace(text="Generate a PDF report on October sales.",
                            segments=[{"avg_logprob": -0.2, "no_speech_prob": 0.1}])

    async def run():
        app, handlers, transport, client = application(router, transport=DocumentTelegram(), audio=audio)
        async with app:
            await app.start()
            await asyncio.gather(send(app, handlers, 600, text="Give me a report of unpaid vendors", user=201),
                                 send(app, handlers, 601, voice=voice(), user=202))
            await send(app, handlers, 600, text="Give me a report of unpaid vendors", user=201)
            await send(app, handlers, 602, text="Send me this report as a PDF.", user=202)
            await send(app, handlers, 603, text="Export the previous answer as PDF.", user=201)
            await send(app, handlers, 604, text="/report", user=888)
            await send(app, handlers, 605, text="Create a report of outstanding vendors", user=888)
            await send(app, handlers, 606, voice=voice(), user=888)
            await send(app, handlers, 607, text="/report", user=201, chat=-3, kind="group")
            assert len(transport.documents) == 4 and transport.calls["sendDocument"] == 4
            assert len({item[1] for item in transport.documents}) == 4
            assert sorted(router.questions) == ["October sales", "unpaid vendors"]
            assert transport.calls["getFile"] == 1
            client.audio.transcriptions.create.assert_called_once()
            for user, name, data, caption in transport.documents:
                assert name.startswith("ledgerflow-") and "workbook evidence" in caption
                expected = "42,11,215.50" if user == 201 else "1,63,75,119.00"
                assert expected in extract(data)[0]
            await app.stop()

    asyncio.run(run())


def test_embedded_pdf_instruction_sends_document(application):
    question = ("Zomato and Swiggy payouts for November, identify pending payments and confirmed shortfalls, "
                "and generate a detailed PDF with supporting evidence.")
    topic = "Zomato and Swiggy payouts for November, identify pending payments and confirmed shortfalls"
    router = Router({topic: (call("aggregator", period=month(11), platforms=["zomato", "swiggy"],
                                  status=["pending_payout", "short_payment"]),)})

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        async with app:
            await app.start()
            await send(app, handlers, 608, text=question)
            assert router.questions == [topic]
            assert transport.calls["sendDocument"] == 1
            assert len(transport.documents) == 1
            text = extract(transport.documents[0][2])[0].casefold()
            assert "pending payout" in text and "short payment" in text
            await app.stop()

    asyncio.run(run())


def test_report_upload_or_render_failure_leaves_latest_verified_scope(application, monkeypatch):
    first = "Show October net sales."
    router = Router({first: (call("sales", period=month(10)),),
                     "unpaid vendors": (call("payables", view="outstanding_vendors"),)})

    async def run():
        app, handlers, transport, _ = application(router, transport=DocumentTelegram())
        async with app:
            await app.start()
            await send(app, handlers, 610, text="/report", user=202)
            assert "Ask a financial question first" in transport.sent[-1][1]
            await send(app, handlers, 611, text=first)
            session = handlers.sessions.for_user(app.bot.id, 201)
            saved = handlers.sessions.latest(session)
            cached = handlers.users[201].report
            transport.fail_upload = True
            await send(app, handlers, 612, text="Give me a report of unpaid vendors.")
            assert transport.calls["sendDocument"] == 1 and not transport.documents
            assert "could not confirm the PDF upload" in transport.sent[-1][1]
            assert handlers.users[201].report is cached and handlers.sessions.latest(session) == saved
            transport.fail_upload = False
            with monkeypatch.context() as patch:
                patch.setattr(handlers.reports, "make", Mock(side_effect=ReportError("The PDF could not be verified.")))
                await send(app, handlers, 613, text="Give me a report of unpaid vendors.")
                assert "could not be verified" in transport.sent[-1][1]
            assert handlers.users[201].report is cached and handlers.sessions.latest(session) == saved
            await send(app, handlers, 614, text="/report")
            assert not transport.documents and "No verified report exists for your latest question" in transport.sent[-1][1]
            await send(app, handlers, 615, text="/report previous")
            assert "1,63,75,119.00" in extract(transport.documents[-1][2])[0]
            assert transport.documents[-1][3].startswith("Earlier verified answer")
            assert router.questions.count(first) == 1 and handlers.sessions.latest(session) == saved
            await app.stop()

    asyncio.run(run())
