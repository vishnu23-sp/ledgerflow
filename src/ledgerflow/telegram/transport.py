"""Telegram polling configuration and bounded Bot API calls."""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta
import json
import logging
from random import uniform
import socket
from time import perf_counter

import httpx
from telegram import Update
from telegram.error import BadRequest, Conflict, Forbidden, InvalidToken, NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.ext import Application, ApplicationBuilder
from telegram.request import BaseRequest, HTTPXRequest

from ledgerflow.telegram.config import TelegramSettings


log = logging.getLogger(__name__)


class ActiveWebhookError(RuntimeError):
    pass


class TelegramHTTPError(NetworkError):
    """Carry HTTP status without storing an authenticated URL or response body."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Telegram HTTP {status}")


class StatusRequest(HTTPXRequest):
    async def do_request(self, url, method, *args, **kwargs) -> tuple[int, bytes]:
        status, body = await super().do_request(url, method, *args, **kwargs)
        if status == 429:
            try:
                delay = json.loads(body)["parameters"]["retry_after"]
            except (ValueError, KeyError, TypeError):
                delay = None
            if type(delay) is not int or delay <= 0:
                raise TelegramHTTPError(status)
        # Preserve PTB's typed authentication, conflict and rate-limit responses.
        # A 404 on the file endpoint describes that path, rather than Bot API authentication.
        if status >= 400 and (status >= 500 or status == 408 or
                              (method == "GET" and status != 429) or
                              status not in {400, 401, 403, 404, 409, 429}):
            raise TelegramHTTPError(status)
        return status, body


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("httpx", "httpcore", "telegram", "groq", "langsmith"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.CRITICAL + 1)


def _causes(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__


def error_category(error: BaseException) -> str:
    if isinstance(error, InvalidToken):
        return "telegram_authentication"
    if isinstance(error, Conflict):
        return "telegram_polling_conflict"
    if isinstance(error, RetryAfter):
        return "telegram_rate_limit"
    if isinstance(error, Forbidden):
        return "telegram_forbidden"
    if isinstance(error, TelegramHTTPError):
        if error.status == 429:
            return "telegram_rate_limit"
        if error.status == 408:
            return "telegram_http_timeout"
        if error.status >= 500:
            return "telegram_service_failure"
        if error.status in {400, 404, 410}:
            return "telegram_file_path_unavailable"
        return "telegram_http_error"
    causes = tuple(_causes(error))
    if any(isinstance(cause, socket.gaierror) for cause in causes):
        return "telegram_dns"
    for cause in causes:
        if isinstance(cause, httpx.ConnectTimeout):
            return "telegram_connect_timeout"
        if isinstance(cause, httpx.ReadTimeout):
            return "telegram_read_timeout"
        if isinstance(cause, httpx.WriteTimeout):
            return "telegram_write_timeout"
        if isinstance(cause, httpx.PoolTimeout):
            return "telegram_pool_timeout"
        if isinstance(cause, httpx.ConnectError):
            return "telegram_connect_error"
    if isinstance(error, TimedOut):
        return "telegram_timeout"
    if isinstance(error, BadRequest):
        return "telegram_chat_unavailable" if "chat not found" in str(error).casefold() else "telegram_bad_request"
    if isinstance(error, NetworkError):
        return "telegram_network"
    if isinstance(error, ActiveWebhookError):
        return "telegram_active_webhook"
    return "telegram_error" if isinstance(error, TelegramError) else "internal"


def _transient(error: TelegramError) -> bool:
    if isinstance(error, TelegramHTTPError):
        return error.status in {408, 429, 500, 502, 503, 504}
    if isinstance(error, NetworkError) and not isinstance(error, BadRequest):
        for cause in _causes(error):
            if isinstance(cause, socket.gaierror):
                return cause.errno in {socket.EAI_AGAIN, 11002}
            if isinstance(cause, (httpx.UnsupportedProtocol, httpx.LocalProtocolError)):
                return False
        return True
    return isinstance(error, RetryAfter)


def retry_delay(settings: TelegramSettings, error: TelegramError, attempt: int) -> float | None:
    if not _transient(error):
        return None
    if isinstance(error, RetryAfter):
        wait = error.retry_after
        wait = wait.total_seconds() if isinstance(wait, timedelta) else float(wait)
        return max(0, wait) if wait <= settings.retry_max_delay else None
    ceiling = min(settings.retry_max_delay, settings.retry_base_delay * 2**attempt)
    return uniform(ceiling / 2, ceiling)


@dataclass
class ApiCalls:
    settings: TelegramSettings
    retries: int = 0
    elapsed_ms: float = 0

    async def run[T](self, operation: Callable[[], Awaitable[T]], *, replay_safe: bool = False,
                     stage: str = "send_message") -> T:
        started = perf_counter()
        try:
            return await self._run(operation, replay_safe, stage)
        finally:
            self.elapsed_ms += (perf_counter() - started) * 1000

    async def _run[T](self, operation: Callable[[], Awaitable[T]], replay_safe: bool, stage: str) -> T:
        for attempt in range(self.settings.max_retries + 1):
            try:
                return await operation()
            except TelegramError as error:
                log.warning("Telegram %s failed category=%s exception=%s http_status=%s attempt=%s",
                            stage, error_category(error), type(error).__name__,
                            getattr(error, "status", 429 if isinstance(error, RetryAfter) else None), attempt + 1)
                delay = retry_delay(self.settings, error, attempt)
                if (delay is None or attempt == self.settings.max_retries
                        or not (replay_safe or isinstance(error, RetryAfter))):
                    raise
                await asyncio.sleep(delay)
            self.retries += 1
        raise AssertionError("The bounded Telegram operation did not complete.")


async def check_polling(app: Application, settings: TelegramSettings) -> None:
    state = await ApiCalls(settings).run(app.bot.get_webhook_info, replay_safe=True, stage="get_webhook_info")
    if state.url:
        raise ActiveWebhookError("This bot already uses a webhook.")


def build_polling_app(settings: TelegramSettings, *, request: BaseRequest | None = None,
                      polling_request: BaseRequest | None = None,
                      ready: Callable[[Application], None] | None = None) -> Application:
    async def post_init(app: Application) -> None:
        await check_polling(app, settings)
        if ready:
            ready(app)
        log.info("Telegram authorized-private polling is starting for @%s.", app.bot.username)

    async def report_error(_update: object, context) -> None:
        category = error_category(context.error)
        log.warning("Telegram event error %s", category)
    def connection(pool_size: int) -> StatusRequest:
        return StatusRequest(connection_pool_size=pool_size,
                             connect_timeout=settings.connect_timeout or min(6, settings.request_timeout),
                             read_timeout=settings.read_timeout or settings.request_timeout,
                             write_timeout=settings.request_timeout, pool_timeout=settings.request_timeout)

    builder = (ApplicationBuilder().token(settings.token.get_secret_value()).concurrent_updates(False)
               .request(request if request is not None else connection(settings.max_concurrent_requests * 2))
               .get_updates_request(polling_request if polling_request is not None else connection(1)).post_init(post_init))
    app = builder.build()
    app.add_error_handler(report_error)
    return app


async def poll_updates(app: Application, settings: TelegramSettings) -> None:
    """Keep the offset across a bounded outage. Let durable claims handle replays after restart."""
    offset: int | None = None
    failed_batches = 0
    ready = False
    while app.running:
        try:
            updates = await ApiCalls(settings).run(
                lambda: app.bot.get_updates(offset=offset, timeout=10, allowed_updates=[Update.MESSAGE]),
                replay_safe=True, stage="get_updates",
            )
        except TelegramError as error:
            delay = retry_delay(settings, error, failed_batches + settings.max_retries)
            failed_batches += 1
            if delay is None or failed_batches >= settings.poll_failure_limit:
                raise
            await asyncio.sleep(delay)
            continue
        if failed_batches:
            log.info("Telegram polling recovered after %s failed retry batches.", failed_batches)
            failed_batches = 0
        if not ready:
            log.info("Telegram polling ready. First update request succeeded.")
            ready = True
        for update in updates:
            await app.update_queue.put(update)
            offset = update.update_id + 1


async def run_service(app: Application, settings: TelegramSettings) -> None:
    try:
        await ApiCalls(settings).run(app.initialize, replay_safe=True, stage="get_me")
        if app.post_init:
            await app.post_init(app)
        await app.start()
        await poll_updates(app, settings)
    finally:
        if app.running:
            await app.stop()
        await app.shutdown()


def run_polling(app: Application, settings: TelegramSettings) -> None:
    try:
        asyncio.run(run_service(app, settings))
    except KeyboardInterrupt:
        log.info("Telegram polling stopped.")
