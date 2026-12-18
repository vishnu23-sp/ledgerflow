import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram.error import BadRequest, Conflict, NetworkError, RetryAfter, TimedOut
from telegram.ext import CommandHandler

from ledgerflow.telegram.transport import (
    ApiCalls, StatusRequest, TelegramHTTPError, build_polling_app, error_category, poll_updates, run_service,
)
from test_telegram_integration import MockTelegram, settings


@pytest.mark.parametrize(("cause", "category"), [
    (httpx.ConnectTimeout("secret"), "telegram_connect_timeout"),
    (httpx.ReadTimeout("secret"), "telegram_read_timeout"),
    (httpx.PoolTimeout("secret"), "telegram_pool_timeout"),
    (httpx.ConnectError("secret"), "telegram_connect_error"),
    (socket.gaierror(socket.EAI_AGAIN, "secret"), "telegram_dns"),
])
def test_transport_distinguishes_causes_without_logging_exception_text(cause, category, caplog):
    error = NetworkError("authenticated url secret")
    error.__cause__ = cause
    operation = AsyncMock(side_effect=error)
    with pytest.raises(NetworkError):
        asyncio.run(ApiCalls(settings(TELEGRAM_MAX_RETRIES=0)).run(operation, stage="get_file"))
    assert f"get_file failed category={category}" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize(("status", "url", "category"), [
    (404, "https://example.test/file/token/voice.ogg", "telegram_file_path_unavailable"),
    (503, "https://example.test/getFile", "telegram_service_failure"),
    (408, "https://example.test/getFile", "telegram_http_timeout"),
])
def test_http_status_classification_does_not_keep_authenticated_url(status, url, category):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(status, content=b"private error response"))
        async with StatusRequest(httpx_kwargs={"transport": transport}) as request:
            with pytest.raises(TelegramHTTPError) as caught:
                await request.do_request(url, "GET" if "/file/" in url else "POST")
        assert caught.value.status == status and error_category(caught.value) == category
        assert str(caught.value) == f"Telegram HTTP {status}"

    asyncio.run(run())


def test_retry_delays_and_replay_safety(monkeypatch):
    monkeypatch.setenv("PTB_TIMEDELTA", "true")
    sleep = AsyncMock()
    monkeypatch.setattr("ledgerflow.telegram.transport.asyncio.sleep", sleep)
    monkeypatch.setattr("ledgerflow.telegram.transport.uniform", lambda low, high: high)
    config = settings(TELEGRAM_MAX_RETRIES=3, TELEGRAM_RETRY_BASE_DELAY=1, TELEGRAM_RETRY_MAX_DELAY=3)
    operation = AsyncMock(side_effect=[TelegramHTTPError(503), TimedOut(), RetryAfter(3), "ok"])
    api = ApiCalls(config)
    assert asyncio.run(api.run(operation, replay_safe=True, stage="get_file")) == "ok"
    assert [entry.args[0] for entry in sleep.await_args_list] == [1, 2, 3]
    assert api.retries == 3
    for error, safe in [(BadRequest("invalid file identifier"), True), (Conflict("duplicate poller"), True),
                        (RetryAfter(4), True), (TimedOut(), False), (TelegramHTTPError(503), False)]:
        operation = AsyncMock(side_effect=error)
        with pytest.raises(type(error)):
            asyncio.run(ApiCalls(config).run(operation, replay_safe=safe))
        operation.assert_awaited_once()


def test_polling_recovers_using_same_offset_and_resets_failure_budget(monkeypatch):
    monkeypatch.setattr("ledgerflow.telegram.transport.asyncio.sleep", AsyncMock())
    app = SimpleNamespace(running=True, update_queue=SimpleNamespace(put=AsyncMock()))
    update = SimpleNamespace(update_id=64)
    offsets = []

    async def get_updates(**params):
        offsets.append(params["offset"])
        match len(offsets):
            case 1 | 3:
                raise TimedOut()
            case 2:
                return [update]
            case _:
                app.running = False
                return []

    app.bot = SimpleNamespace(get_updates=get_updates)
    asyncio.run(poll_updates(app, settings(TELEGRAM_MAX_RETRIES=0, TELEGRAM_POLL_FAILURE_LIMIT=2)))
    assert offsets == [None, None, 65, 65]
    app.update_queue.put.assert_awaited_once_with(update)


@pytest.mark.parametrize(("failure", "calls"), [(TimedOut(), 4), (Conflict("other instance"), 1)])
def test_polling_stops_after_retry_budget_or_conflict(monkeypatch, failure, calls):
    monkeypatch.setattr("ledgerflow.telegram.transport.asyncio.sleep", AsyncMock())
    poll = AsyncMock(side_effect=failure)
    app = SimpleNamespace(running=True, bot=SimpleNamespace(get_updates=poll))
    with pytest.raises(type(failure)):
        asyncio.run(poll_updates(app, settings(TELEGRAM_MAX_RETRIES=1, TELEGRAM_POLL_FAILURE_LIMIT=2)))
    assert poll.await_count == calls


def test_service_dispatches_after_network_recovery_and_stops_on_conflict():
    config = settings(TELEGRAM_MAX_RETRIES=1, TELEGRAM_RETRY_BASE_DELAY=0.001)
    regular = MockTelegram()
    processed = asyncio.Event()

    class Polling(MockTelegram):
        async def do_request(self, url, method, request_data=None, **timeouts):
            assert url.endswith("/getUpdates")
            self.calls["poll"] += 1
            if self.calls["poll"] == 1:
                raise TimedOut()
            if self.calls["poll"] == 2:
                result = [{"update_id": 17, "message": {"message_id": 7, "date": 1, "text": "/help",
                           "from": {"id": 201, "is_bot": False, "first_name": "Test"},
                           "chat": {"id": 201, "type": "private"},
                           "entities": [{"type": "bot_command", "offset": 0, "length": 5}]}}]
                return 200, json.dumps({"ok": True, "result": result}).encode()
            await asyncio.wait_for(processed.wait(), timeout=1)
            assert request_data.parameters["offset"] == 18
            return 409, b'{"ok":false,"description":"Other polling instance"}'

    poll = Polling()
    app = build_polling_app(config, request=regular, polling_request=poll)

    async def handled(update, context):
        assert update.update_id == 17
        processed.set()

    app.add_handler(CommandHandler("help", handled))
    with pytest.raises(Conflict):
        asyncio.run(run_service(app, config))
    assert not app.running and processed.is_set()
    assert regular.calls == {"getMe": 1, "getWebhookInfo": 1}
