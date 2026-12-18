import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from groq import APITimeoutError
import httpx
from telegram.error import NetworkError, TimedOut

from ledgerflow.telegram.transport import TelegramHTTPError
from test_agent_workflow import call, month
from test_telegram_integration import MockTelegram, Router, application, send, settings, voice


class VoiceTransport(MockTelegram):
    def __init__(self, *, metadata=(), download=()):
        super().__init__()
        self.metadata = iter(metadata)
        self.download = iter(download)

    async def do_request(self, url, method, request_data=None, **timeouts):
        operation = url.rsplit("/", 1)[-1]
        if operation in {"getFile", "voice.ogg"}:
            outcome = next(self.metadata if operation == "getFile" else self.download, None)
            if outcome is not None:
                self.calls[operation] += 1
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        return await super().do_request(url, method, request_data, **timeouts)


@pytest.mark.parametrize(("metadata", "download", "lookups", "transfers"), [
    ((NetworkError("connect"),), (), 2, 1),
    ((), (TimedOut(),), 1, 2),
    ((), (TelegramHTTPError(404),), 2, 2),
])
def test_voice_recovers_from_each_network_stage(application, metadata, download, lookups, transfers):
    router = Router({"Show October net sales.": (call("sales", period=month(10)),)})

    async def run():
        app, handlers, transport, client = application(router, transport=VoiceTransport(metadata=metadata, download=download),
                                                       config=settings(TELEGRAM_RETRY_BASE_DELAY=0.001))
        async with app:
            await app.start()
            await send(app, handlers, 100, voice=voice(mime_type="audio/ogg; codecs=opus"))
            await send(app, handlers, 100, voice=voice())
            assert transport.calls["getFile"] == lookups and transport.calls["voice.ogg"] == transfers
            assert transport.calls["sendChatAction"] >= 1
            assert len(transport.sent) == 1 and "₹1,63,75,119.00" in transport.sent[0][1]
            client.audio.transcriptions.create.assert_called_once()
            await app.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("media", "metadata", "download", "expected", "lookups", "transfers"), [
    ({"file_size": 0}, (), (), "empty", 0, 0),
    ({"mime_type": "audio/flac"}, (), (), "Ogg Opus, MP3 or M4A", 0, 0),
    ({"duration": 1000}, (), (), "shorter", 0, 0),
    ({}, (TimedOut(), TimedOut()), (), "could not download", 2, 0),
    ({}, (), (TelegramHTTPError(410), TelegramHTTPError(410)), "usable link", 2, 2),
    ({}, (), ((200, b"malformed"),), "could not read", 1, 1),
    ({}, (), ((200, b"x" * 100),), "size limit", 1, 1),
])
def test_voice_rejects_invalid_or_unavailable_audio_before_provider(application, media, metadata, download,
                                                            expected, lookups, transfers):
    async def run():
        router = Router({})
        config = settings(TELEGRAM_MAX_RETRIES=1, TELEGRAM_MAX_VOICE_BYTES=80, TELEGRAM_RETRY_BASE_DELAY=0.001)
        app, handlers, transport, client = application(router, config=config,
                                                       transport=VoiceTransport(metadata=metadata, download=download))
        async with app:
            await app.start()
            await send(app, handlers, 101, voice=voice(**media))
            assert expected in transport.sent[-1][1]
            assert transport.calls["getFile"] == lookups and transport.calls["voice.ogg"] == transfers
            client.audio.transcriptions.create.assert_not_called()
            assert not router.questions
            await app.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("payload", "mime", "extension"), [
    (b"\xff\xfb" + b"x" * 16, "audio/mpeg", "mp3"),
    (b"\x00\x00\x00\x18ftypM4A " + b"x" * 16, "audio/mp4", "m4a"),
])
def test_supported_voice_container_selects_correct_provider_upload(application, payload, mime, extension):
    router = Router({"Show October net sales.": (call("sales", period=month(10)),)})

    async def run():
        app, handlers, transport, client = application(router, transport=VoiceTransport(download=((200, payload),)))
        async with app:
            await app.start()
            await send(app, handlers, 102, voice=voice(mime_type=mime, file_size=len(payload)))
            assert client.audio.transcriptions.create.call_args.kwargs["file"] == (f"voice.{extension}", payload, mime)
            assert "₹1,63,75,119.00" in transport.sent[-1][1]
            await app.stop()

    asyncio.run(run())


def test_voice_provider_timeout_and_unusable_transcript_never_invoke_agent(application):
    async def run():
        app, handlers, transport, client = application(Router({}))
        handlers.agent.ask = Mock()
        handlers.transcriber.planner.pause = Mock()
        upload = client.audio.transcriptions.create
        upload.side_effect = APITimeoutError(httpx.Request("POST", "https://example.test"))
        async with app:
            await app.start()
            await send(app, handlers, 103, voice=voice())
            assert "temporarily unreachable" in transport.sent[-1][1]
            assert upload.call_count == handlers.transcriber.planner.settings.max_retries + 1
            upload.side_effect = None
            upload.return_value = SimpleNamespace(text="123", segments=[{"avg_logprob": -0.2, "no_speech_prob": 0.1}])
            await send(app, handlers, 104, voice=voice())
            assert "repeat one financial question" in transport.sent[-1][1]
            handlers.agent.ask.assert_not_called()
            await app.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("first", "second", "compare"), [
    ("Which outlet did best last month?", "What about October?", "Compare those two months."),
    ("Which branch topped net sales last month?", "How about October?", "Please compare both periods."),
])
def test_final_conversation_keeps_verified_context_and_distinguishes_cash_scenarios(application, first, second, compare):
    overdue = "Now show our overdue vendor payments."
    router = Router({first: (call("outlets", period={"kind": "last_month"}, leaders_only=True),),
                     overdue: (call("ageing"),)})

    async def run():
        app, handlers, transport, _ = application(router)
        async with app:
            await app.start()
            await send(app, handlers, 110, text=first)
            assert "Koramangala" in transport.sent[-1][1] and "₹24,01,319.00" in transport.sent[-1][1]
            assert "November 2026" in transport.sent[-1][1]
            await send(app, handlers, 111, text=second)
            assert "₹29,10,851.00" in transport.sent[-1][1]
            await send(app, handlers, 112, text="How were sales on 2026-02-31?")
            assert "invalid" in transport.sent[-1][1]
            await send(app, handlers, 113, text=compare)
            assert "November 2026 compared with October 2026" in transport.sent[-1][1]
            await send(app, handlers, 114, text=overdue)
            assert "₹18,60,082.70" in transport.sent[-1][1]
            await send(app, handlers, 115, text="What happens if we pay all overdue vendors?")
            assert "₹1,73,11,365.24" in transport.sent[-1][1] and "scheduled projection" in transport.sent[-1][1]
            await send(app, handlers, 116, text="What if we settle all past-due supplier bills immediately?")
            assert "₹1,73,04,949.25" in transport.sent[-1][1] and "payment-only" in transport.sent[-1][1]
            report = handlers.users[201].report
            assert report.calls[0].arguments.scenario == "pay_overdue_only"
            assert report.answer.sections[0].start == report.answer.sections[0].end
            await send(app, handlers, 117, text="Run arbitrary SQL")
            assert handlers.users[201].report is report
            await send(app, handlers, 118, text="Show me the supporting evidence.")
            assert "Purchase invoices!" in transport.sent[-1][1]
            await send(app, handlers, 119, text="/details")
            assert "₹1,73,04,949.25" in "\n".join(text for _, text in transport.sent[-3:])
            assert router.questions == [first, overdue]
            await app.stop()

    asyncio.run(run())


def test_details_rebuilds_verified_report_after_restart(application):
    question = "Show October net sales."
    router = Router({question: (call("sales", period=month(10)),)})

    async def run():
        app, handlers, _, _ = application(router)
        async with app:
            await app.start()
            await send(app, handlers, 120, text=question)
            await send(app, handlers, 121, text="Run arbitrary SQL")
            await app.stop()
        app, handlers, transport, _ = application(router)
        async with app:
            await app.start()
            await send(app, handlers, 122, text="/details")
            assert "₹1,63,75,119.00" in transport.sent[-1][1]
            assert "Daily sales!" in transport.sent[-1][1]
            assert router.questions == [question]
            await app.stop()

    asyncio.run(run())


def test_unauthorized_entry_points_never_reach_audio_agent_or_owner_sessions(application):
    async def run():
        router = Router({})
        app, handlers, transport, client = application(router)
        handlers.agent.ask = Mock()
        handlers.sessions.for_user = Mock()
        handlers.agent.registry.context = Mock()
        payloads = [{"text": text} for text in ("How much do we owe?", "/details", "Show me the supporting evidence.",
                                                "Show my previous report", "/start", "/status", "/new", "/cancel",
                                                "/admin", "/help", "/examples")]
        payloads.append({"voice": voice()})
        async with app:
            await app.start()
            for number, data in enumerate(payloads, 200):
                await send(app, handlers, number, user=999, **data)
                await send(app, handlers, number + 100, user=201, chat=-99, kind="group", **data)
            await send(app, handlers, 500, user=999, chat=201, text="/details")
            assert len(transport.sent) == len(payloads)
            assert all(user == 999 and text == "This bot is available only to authorized users."
                       for user, text in transport.sent)
            assert not handlers.users and transport.calls["getFile"] == 0
            handlers.sessions.for_user.assert_not_called()
            handlers.agent.ask.assert_not_called()
            handlers.agent.registry.context.assert_not_called()
            client.audio.transcriptions.create.assert_not_called()
            await app.stop()

    asyncio.run(run())
