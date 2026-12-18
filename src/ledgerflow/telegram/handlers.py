"""Ordered, authorization-first Telegram handlers."""

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
import logging
from os import getpid
from pathlib import Path
from time import perf_counter
from traceback import walk_tb
from typing import Literal
from uuid import uuid4

import duckdb
from telegram import Bot, Chat, InputFile, LinkPreviewOptions, Message, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from ledgerflow.agents.answer import Answer
from ledgerflow.agents.cancellation import TurnCancellation
from ledgerflow.agents.followups import fill_clarification
from ledgerflow.agents.graph import DeferredCheckpoint, FinancialAgent, Turn
from ledgerflow.agents.intent import ValidatedCall, restricted_question
from ledgerflow.agents.memory import ConversationAccessError, Session
from ledgerflow.reports.intent import ReportRequest, parse_report_request
from ledgerflow.reports.service import ReportError, Reports
from ledgerflow.telegram.config import TelegramSettings
from ledgerflow.telegram.formatting import format_evidence, format_response, split_message
from ledgerflow.telegram.input import ChatInput, normalize_question, normalize_voice, report_request
from ledgerflow.telegram.sessions import ACTIVE_STAGES, RequestStage, TelegramSessions
from ledgerflow.telegram.transport import ApiCalls, error_category
from ledgerflow.telegram.voice import BadVoice, GroqTranscriber, Transcript, transcribe_voice


log = logging.getLogger(__name__)
_HELP = ("Ask about sales, outlets, delivery payouts, vendor bills, bank balances, or cash scenarios. "
         "Type a question or send an English voice note. Use /new to start fresh, /details for the breakdown, "
         "/report to export the latest answer as PDF, /status for workbook coverage, and /cancel to cancel a request.")
_EXAMPLES = ("What were our Zomato payouts in October?\nWhich vendors still have unpaid balances?\n"
             "Which outlet performed best last month?\nWhat happens if we pay all overdue vendors?")
_COMMANDS = ("start", "help", "examples", "new", "status", "cancel", "details", "report")
_VOICE_REPLIES = {
    "voice_network": "Speech transcription is temporarily unreachable. Please try again or type the question.",
    "voice_rate_limit": "Speech transcription is busy. Please try again shortly or type the question.",
    "voice_invalid_media": "Speech transcription could not read the audio. Record a fresh voice note or type the question.",
}


def _exception_trace(error: BaseException) -> list[dict]:
    """Record stack coordinates without exception messages, source lines or local values."""
    chain = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append({
            "exception": type(error).__name__,
            "frames": [{"file": Path(frame.f_code.co_filename).name, "function": frame.f_code.co_name, "line": line}
                       for frame, line in walk_tb(error.__traceback__)],
        })
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return chain


@dataclass(frozen=True)
class FinancialInput:
    identifier: str
    session: Session
    original: str
    normalized: ChatInput
    modality: Literal["text", "voice"]


@dataclass(frozen=True)
class Incoming:
    message: Message
    command: str | None
    started: float
    financial: FinancialInput | None = None


@dataclass
class LastReport:
    answer: Answer
    calls: tuple[ValidatedCall, ...]
    detail_pages: tuple[tuple[str, ...], ...]
    next_page: int = 0
    question: str = ""
    complete_document: bool = False
    document_mode: str = ""
    request_id: str | None = None


@dataclass
class UserQueue:
    pending: deque[Incoming] = field(default_factory=deque)
    runner: asyncio.Task | None = None
    active: TurnCancellation | None = None
    report: LastReport | None = None
    retry_report: LastReport | None = None
    retry_checkpoint: DeferredCheckpoint | None = None


def private_sender(message: Message) -> int | None:
    sender = message.from_user
    if (message.chat.type != Chat.PRIVATE or message.sender_chat is not None or sender is None
            or sender.is_bot or sender.id != message.chat.id):
        return None
    return sender.id


class TelegramHandlers:
    def __init__(self, settings: TelegramSettings, agent: FinancialAgent, sessions: TelegramSessions,
                 transcriber: GroqTranscriber):
        self.settings = settings
        self.agent = agent
        self.sessions = sessions
        self.transcriber = transcriber
        self.reports = Reports(agent.registry)
        self.requests = asyncio.Semaphore(settings.max_concurrent_requests)
        self.users: dict[int, UserQueue] = {}

    def install(self, app: Application) -> None:
        for name in _COMMANDS:
            app.add_handler(CommandHandler(name, self.receive))
        app.add_handler(MessageHandler(filters.ALL, self.receive))

    async def receive(self, update: Update, context) -> None:
        message = update.message
        if message is None or (user := private_sender(message)) is None:
            return
        if not await asyncio.to_thread(self.sessions.claim, context.bot.id, update.update_id):
            return
        if user not in self.settings.allowed_user_ids:
            await self._notice(context.bot, user, "This bot is available only to authorized users.")
            log.info("Telegram access denied.")
            return
        text = (message.text or "").strip()
        command = text.split(maxsplit=1)[0][1:].split("@", 1)[0].casefold() if text.startswith("/") else None
        state = self.users.setdefault(user, UserQueue())
        if command == "cancel":
            cancelled = state.active is not None and state.active.cancel()
            await self._notice(context.bot, user, "Request cancelled." if cancelled else "There is no cancellable request.")
            return
        if len(state.pending) >= 3:
            await self._notice(context.bot, user, "Several requests are queued. Please wait for a reply.")
            return
        financial = None
        if command is None and (message.voice or message.text):
            raw = message.text or ""
            parsed = normalize_question(raw)
            document = parse_report_request(parsed.question)
            if message.voice or (not report_request(parsed.question) and (not document or document.mode != "previous")):
                session = await asyncio.to_thread(self.sessions.for_user, context.bot.id, user)
                financial = FinancialInput(str(uuid4()), session, raw, parsed, "voice" if message.voice else "text")
                await asyncio.to_thread(self.sessions.begin_request, session, financial.identifier)
                self._log_stage(financial, "received")
        state.pending.append(Incoming(message, command, perf_counter(), financial))
        if state.runner is None:
            state.runner = context.application.create_task(self._drain(context.bot, user, state), update=update)

    async def _drain(self, bot: Bot, user: int, state: UserQueue) -> None:
        try:
            while state.pending:
                job = state.pending.popleft()
                api = ApiCalls(self.settings)
                try:
                    if job.command:
                        await self._command(bot, user, state, job, api)
                        command = job.command if job.command in _COMMANDS else "unknown"
                        log.info("Telegram command delivered %s in %.0f ms", command, api.elapsed_ms)
                    else:
                        await self._question(bot, user, state, job, api)
                except TelegramError as error:
                    log.warning("Telegram delivery or download failed %s", error_category(error))
                    if job.financial:
                        await asyncio.to_thread(self._stage, job.financial, "failed")
                        await self._notice(bot, user, "I could not confirm delivery of that answer. You can resend the question if it did not arrive.")
                except Exception as error:
                    log.error("Telegram request failed internally request_id=%s trace=%s",
                              job.financial.identifier if job.financial else None, json.dumps(_exception_trace(error)))
                    if job.financial:
                        await asyncio.to_thread(self._stage, job.financial, "failed")
                    await self._notice(bot, user, "The request could not be completed. Please try again.")
                finally:
                    state.active = None
        finally:
            state.runner = None

    async def _command(self, bot: Bot, user: int, state: UserQueue, job: Incoming, api: ApiCalls) -> None:
        match job.command:
            case "start":
                text = "LedgerFlow answers financial questions from the verified restaurant workbook.\n\n" + _HELP
            case "help":
                text = _HELP
            case "examples":
                text = _EXAMPLES
            case "new":
                session = await asyncio.to_thread(self.sessions.for_user, bot.id, user)
                queued = tuple(pending.financial.identifier for pending in state.pending if pending.financial)
                await asyncio.to_thread(self.sessions.reset, session, queued)
                state.report = None
                state.retry_report = None
                state.retry_checkpoint = None
                text = "Started a new financial conversation."
            case "status":
                try:
                    snapshot = await asyncio.to_thread(self.agent.registry.context)
                    text = f"LedgerFlow is available. Verified workbook cutoff {snapshot.cutoff}."
                except (duckdb.Error, OSError, ValueError):
                    text = "LedgerFlow is running. The financial dataset is temporarily unavailable."
            case "details":
                if state.report:
                    await self._previous_report(bot, user, state.report, "details", api)
                else:
                    await self._question(bot, user, state, job, api, requested_report="details")
                return
            case "report":
                option = (job.message.text or "").split(maxsplit=1)
                if len(option) == 2 and option[1].strip().casefold() != "previous":
                    text = "Use /report for your latest question or /report previous for the last successful answer."
                else:
                    await self._question(bot, user, state, job, api,
                                         requested_report="pdf_previous" if len(option) == 2 else "pdf")
                    return
            case _:
                text = "Unknown command. Use /help for available commands."
        await self._deliver(bot, user, split_message(text), api)

    async def _previous_report(self, bot: Bot, user: int, report: LastReport, request: str, api: ApiCalls) -> None:
        if request == "evidence":
            messages = format_evidence(report.answer, report.calls)
        elif report.detail_pages:
            page = report.next_page
            messages = report.detail_pages[page]
            if page + 1 < len(report.detail_pages):
                messages = (*messages, "Use /details for the next part of the breakdown.")
            await self._deliver(bot, user, messages, api)
            report.next_page = (page + 1) % len(report.detail_pages)
            return
        else:
            messages = ("The latest verified answer has no additional breakdown.",)
        await self._deliver(bot, user, messages, api)

    async def _question(self, bot: Bot, user: int, state: UserQueue, job: Incoming, api: ApiCalls,
                        *, requested_report: str | None = None) -> None:
        incoming = job.message
        financial = job.financial
        raw_text = financial.original if financial else incoming.text or ""
        outcome: RequestStage = "failed"
        if len(raw_text) > 2000:
            if financial:
                await asyncio.to_thread(self._stage, financial, "clarification_required")
            await self._deliver(bot, user, ("Please keep text questions within 2,000 characters.",), api)
            return
        pdf = (ReportRequest("previous", allow_older=requested_report == "pdf_previous")
               if requested_report in {"pdf", "pdf_previous"} else None)
        if pdf:
            requested_report = None
        question = "Show me the supporting evidence." if requested_report else ""
        if incoming.voice is None and requested_report is None and pdf is None:
            parsed = financial.normalized if financial else normalize_question(raw_text)
            if parsed.issue:
                prompt = ("The paste contains several chat messages. Copy just the financial question you want answered."
                          if parsed.issue == "multiple_messages" else
                          "Send a text question or an English Telegram voice note.")
                if financial:
                    await asyncio.to_thread(self._stage, financial, "clarification_required")
                await self._deliver(bot, user, (prompt,), api)
                return
            question = parsed.question
            if request := report_request(question):
                if state.report:
                    await self._previous_report(bot, user, state.report, request, api)
                    return
                requested_report = request
                question = "Show me the supporting evidence."
        gate = TurnCancellation()
        state.active = gate
        mode = "voice" if incoming.voice else "text"
        result: Turn | None = None
        transcript: Transcript | None = None
        issue = None
        work_started = perf_counter()
        typing = asyncio.create_task(self._typing(bot, user))
        try:
            async with self.requests:
                if gate.cancelled:
                    issue = "cancelled"
                    outcome = "cancelled"
                    return
                if incoming.voice:
                    try:
                        transcript = await transcribe_voice(incoming.voice, bot, self.settings, api, self.transcriber,
                                                            cancellation=gate)
                    except TelegramError as error:
                        issue = error_category(error)
                        if gate.finish():
                            text = ("Telegram is limiting file requests. Please wait a moment or type the question."
                                    if issue == "telegram_rate_limit" else
                                    "I could not download the voice note. You can resend it or type the question.")
                            await self._notice(bot, user, text)
                        return
                    if gate.cancelled:
                        issue = "cancelled"
                        outcome = "cancelled"
                        return
                    if transcript.error or transcript.uncertain:
                        issue = transcript.error or "uncertain_transcript"
                        outcome = "failed" if transcript.error else "clarification_required"
                        if gate.finish():
                            prompt = _VOICE_REPLIES.get(issue, "I could not reliably transcribe that voice note. "
                                                       "Please type the question or resend a clear recording, "
                                                       "including any names, dates and amounts.")
                            await self._deliver(bot, user, (prompt,), api)
                        return
                    spoken = normalize_voice(transcript.text)
                    if financial:
                        financial = replace(financial, original=transcript.text, normalized=spoken)
                    if spoken.issue or not any(char.isalpha() for char in spoken.question):
                        issue = "uncertain_transcript"
                        outcome = "clarification_required"
                        if gate.finish():
                            await self._deliver(bot, user, ("Please repeat one financial question, or type it in the chat.",), api)
                        return
                    question = spoken.question
                    if request := report_request(question):
                        if financial:
                            await asyncio.to_thread(self.sessions.drop_candidate, financial.session, financial.identifier)
                            financial = None
                        if state.report:
                            if gate.finish():
                                await self._previous_report(bot, user, state.report, request, api)
                            return
                        requested_report = request
                        question = "Show me the supporting evidence."
                if financial:
                    pending = await asyncio.to_thread(self.sessions.preceding_clarification, financial.session, financial.identifier)
                    if pending and (resolved := fill_clarification(pending[1], pending[0], question)):
                        question = resolved
                pdf = pdf or parse_report_request(question)
                if pdf:
                    if pdf.mode == "previous" and financial:
                        await asyncio.to_thread(self.sessions.drop_candidate, financial.session, financial.identifier)
                        financial = None
                    outcome = await self._pdf_request(bot, user, state, api, gate, pdf, question, financial)
                    return
                session = financial.session if financial else await asyncio.to_thread(self.sessions.for_user, bot.id, user)
                options = self._request_options(financial)
                if financial:
                    await asyncio.to_thread(self._stage, financial, "planning")
                result = await asyncio.to_thread(self.agent.ask, question, session=session, cancellation=gate,
                                                 original_question=financial.original if financial else question,
                                                 defer_commit=bool(financial), **options)
            if gate.cancelled:
                issue = "cancelled"
                outcome = "cancelled"
                return
            reply = format_response(result.answer, calls=result.calls, question=question,
                                    transcript=transcript.text if transcript else None)
            if requested_report == "details" and result.error_category == "source":
                await self._deliver(bot, user, (
                    "Ask a financial question first so I can show the breakdown or supporting evidence.",
                ), api)
                return
            if requested_report and result.evidence_verified and result.answer.status == "answered" and result.answer.sections:
                report = LastReport(result.answer, result.calls, reply.detail_pages, question=question)
                await self._previous_report(bot, user, report, requested_report, api)
                state.report = report
                return
            if financial:
                await asyncio.to_thread(self._stage, financial, "delivering")
            await self._deliver(bot, user, reply.messages, api)
            if result.evidence_verified and result.answer.status == "answered" and result.answer.sections:
                if result.deferred_checkpoint:
                    await asyncio.to_thread(self.agent.commit_delivered, result.deferred_checkpoint)
                state.report = LastReport(result.answer, result.calls, reply.detail_pages, question=question,
                                          request_id=financial.identifier if financial else None)
                state.retry_report = None
                state.retry_checkpoint = None
                outcome = "completed"
            elif result.answer.status == "clarification":
                outcome = "clarification_required"
                if financial and result.error_category:
                    await asyncio.to_thread(self.sessions.remember_clarification, financial.session, financial.identifier,
                                             result.error_category, question)
        except BadVoice as error:
            issue = "invalid_voice"
            if gate.finish():
                await self._deliver(bot, user, (str(error),), api)
        except TelegramError as error:
            issue = error_category(error)
            raise
        finally:
            typing.cancel()
            await asyncio.gather(typing, return_exceptions=True)
            if financial:
                await asyncio.to_thread(self._stage, financial, "cancelled" if gate.cancelled else outcome)
            metrics = asdict(result.metrics) if result else {}
            metrics.update(mode=mode, output_format="pdf" if pdf else "text", lifecycle=outcome,
                           request_id=financial.identifier if financial else metrics.get("request_id"),
                           status=result.answer.status if result else issue or ("report_handled" if pdf else "error"),
                           error_category=issue or metrics.get("error_category"),
                           telegram_ms=round(api.elapsed_ms, 3), telegram_retries=api.retries,
                           transcription_ms=round(transcript.elapsed_ms, 3) if transcript else None,
                           transcription_requests=transcript.requests if transcript else 0,
                           processing_ms=round((perf_counter() - work_started) * 1000, 3),
                           response_ms=round((perf_counter() - job.started) * 1000, 3))
            log.info("Telegram delivery %s", json.dumps(metrics))

    @staticmethod
    def _log_stage(financial: FinancialInput, stage: str) -> None:
        log.info("Telegram financial request %s", json.dumps({"request_id": financial.identifier,
                 "modality": financial.modality, "stage": stage}))

    def _stage(self, financial: FinancialInput, stage: RequestStage) -> None:
        self.sessions.stage_request(financial.session, financial.identifier, stage)
        self._log_stage(financial, stage)

    def _request_options(self, financial: FinancialInput | None) -> dict:
        return {"request_id": financial.identifier, "stage": lambda stage: self._stage(financial, stage)} if financial else {}

    async def _pdf_request(self, bot: Bot, user: int, state: UserQueue, api: ApiCalls, gate: TurnCancellation,
                           request: ReportRequest, question: str, financial: FinancialInput | None = None) -> RequestStage:
        if request.mode == "clarify" or restricted_question(question):
            message = ("Which financial topic and dates should I report on? You can also use /report after a verified answer."
                       if request.mode == "clarify" else "I can export only verified, read-only financial reports.")
            if gate.finish():
                await self._notice(bot, user, message)
            return "clarification_required" if request.mode == "clarify" else "failed"
        started = perf_counter()
        status = "not_delivered"
        phase = "report_scope"
        failure = None
        result = None
        previous = None
        artifact = None
        upload_ms = None
        tools_ms = 0.0
        origin = financial.identifier if financial else None
        delivery_request = origin or str(uuid4())
        retrying = False

        def progress(value: str) -> None:
            nonlocal phase
            phase = value

        try:
            session = financial.session if financial else await asyncio.to_thread(self.sessions.for_user, bot.id, user)
            previous = state.report if request.mode == "previous" else None
            if request.mode == "previous":
                latest = await asyncio.to_thread(self.sessions.latest_request, session)
                _, checkpoint = await asyncio.to_thread(self.sessions.latest, session)
                if not request.allow_older:
                    if latest and latest.stage in ACTIVE_STAGES and any(
                        job.financial and job.financial.identifier == latest.identifier for job in state.pending
                    ):
                        await self._notice(bot, user, "Your latest question is still processing. Try /report after its reply.")
                        return "failed"
                    retrying = bool(latest and latest.stage == "failed" and state.retry_report
                                    and state.retry_report.request_id == latest.identifier)
                    if retrying:
                        previous = state.retry_report
                    elif not latest or latest.stage != "completed":
                        if latest or previous or (checkpoint and checkpoint.calls):
                            await self._notice(bot, user, "No verified report exists for your latest question. Resend it to retry, or use /report previous for the earlier successful answer.")
                        else:
                            await self._notice(bot, user, "Ask a financial question first so I can export a verified report.")
                        return "failed"
                    origin = latest.identifier
                    if previous and previous.request_id != origin:
                        previous = None
                    if not previous and (not checkpoint or checkpoint.request_id != origin):
                        await self._notice(bot, user, "I could not restore the verified report for the latest question. Please ask it again.")
                        return "failed"
                else:
                    origin = previous.request_id if previous else checkpoint.request_id if checkpoint else None
            if previous:
                calls = previous.calls
                document_question = previous.question or "Export of the previous verified financial answer"
                if previous.complete_document and (request.presentation == "executive"
                                                   or request.presentation == previous.document_mode):
                    answer = previous.answer
                else:
                    tool_started = perf_counter()
                    phase = "report_expand"
                    answer = await asyncio.to_thread(self.reports.expand, previous.answer, calls, document_question,
                                                     request.presentation)
                    tools_ms = (perf_counter() - tool_started) * 1000
            else:
                document_question = request.question or "Export of the previous verified financial answer"
                query = request.question if request.mode == "new" else "Show me the supporting evidence."
                if financial:
                    await asyncio.to_thread(self._stage, financial, "planning")
                phase = "financial_result"
                result = await asyncio.to_thread(self.agent.ask, query, session=session, cancellation=gate, document=True,
                                                 document_mode=request.presentation, replay_document=request.mode == "previous",
                                                 original_question=financial.original if financial else question,
                                                 **self._request_options(financial))
                tools_ms = result.tool_latency_ms
                if gate.cancelled:
                    return "cancelled"
                if not result.evidence_verified or result.answer.status != "answered":
                    status = result.error_category or result.answer.status
                    if result.answer.status == "partial":
                        partial = result.answer.model_copy(update={
                            "message": "I could not complete the requested PDF. " + result.answer.message
                        })
                        await self._deliver(bot, user, format_response(partial, calls=result.calls, question=query).messages, api)
                        return "failed"
                    if financial and result.answer.status == "clarification" and result.error_category:
                        await asyncio.to_thread(self.sessions.remember_clarification, financial.session,
                                                 financial.identifier, result.error_category, question)
                    message = ("Ask a financial question first so I can export a verified report."
                               if request.mode == "previous" and result.error_category == "source" else result.answer.message)
                    await self._notice(bot, user, message or "I could not verify the financial result for this report.")
                    return "clarification_required" if result.answer.status == "clarification" else "failed"
                answer, calls = result.answer, result.calls
            if gate.cancelled:
                return "cancelled"
            if result and request.mode == "new" and origin:
                # A verified analysis can be retried if rendering or upload fails. Keep it
                # separate from the previous answer until successful document delivery.
                state.retry_report = LastReport(answer, calls, (), question=document_question,
                                                complete_document=True, document_mode=request.presentation,
                                                request_id=origin)
                state.retry_checkpoint = result.deferred_checkpoint
            await self._notice(bot, user, "Preparing your verified financial PDF.")
            presentation = (previous.document_mode if previous and previous.document_mode and request.presentation == "executive"
                            else request.presentation)
            if financial:
                await asyncio.to_thread(self._stage, financial, "rendering")
            phase = "pdf_render"
            artifact = await asyncio.to_thread(self.reports.make, answer, calls, document_question, presentation,
                                               source_request_id=origin, delivery_request_id=delivery_request,
                                               progress=progress)
            if gate.cancelled:
                return "cancelled"
            if previous and not gate.finish():
                return "cancelled"
            phase = "document_prepare"
            caption = f"{artifact.content.title} · {artifact.content.scope}. Includes verified figures and workbook evidence."
            if request.mode == "previous" and request.allow_older:
                caption = "Earlier verified answer · " + caption
            if financial:
                await asyncio.to_thread(self._stage, financial, "delivering")
            upload_started = perf_counter()
            phase = "telegram_upload"
            try:
                await api.run(lambda: bot.send_document(chat_id=user, document=InputFile(artifact.pdf, filename=artifact.filename),
                                                       caption=caption, parse_mode=None), stage="send_document")
            except TelegramError as error:
                status = error_category(error)
                failure = _exception_trace(error)
                await self._notice(bot, user, "I could not confirm the PDF upload. Check this chat before requesting it again.")
                return "failed"
            finally:
                upload_ms = (perf_counter() - upload_started) * 1000
            status = "delivered"
            try:
                phase = "report_checkpoint"
                if result and result.deferred_checkpoint and request.mode == "new":
                    await asyncio.to_thread(self.agent.commit_delivered, result.deferred_checkpoint)
                if retrying and state.retry_checkpoint:
                    await asyncio.to_thread(self.agent.commit_delivered, state.retry_checkpoint)
                    await asyncio.to_thread(self.sessions.complete_retry, session, origin)
                chat_answer = answer.model_copy(update={"sections": tuple(
                    section.model_copy(update={"evidence": section.evidence[:4]}) for section in answer.sections
                )})
                reply = format_response(chat_answer, calls=calls, question=document_question)
                state.report = LastReport(answer, calls, reply.detail_pages, question=document_question, complete_document=True,
                                          document_mode=presentation, request_id=origin)
                if state.retry_report and state.retry_report.request_id == origin:
                    state.retry_report = None
                    state.retry_checkpoint = None
                phase = "report_archive"
                await asyncio.to_thread(self.reports.archive, artifact)
            except Exception as error:
                failure = _exception_trace(error)
                log.warning("Telegram PDF delivered with a local retention or checkpoint warning.")
            else:
                phase = "completed"
            return "completed"
        except Exception as error:
            status = "report_failed"
            failure = _exception_trace(error)
            if not gate.cancelled:
                message = str(error) if isinstance(error, ReportError) else "The verified PDF could not be generated. Please try again."
                if state.retry_report and state.retry_report.request_id == origin:
                    message += " Your financial analysis was verified. Use /report to retry this document."
                await self._notice(bot, user, message)
            return "cancelled" if gate.cancelled else "failed"
        finally:
            metrics = asdict(artifact.metrics) if artifact else {}
            usage = result.usage if result else None
            if artifact:
                metrics.update(report_id=str(artifact.content.identifier), generated_at=artifact.content.generated_at.isoformat(),
                               sha256=sha256(artifact.pdf).hexdigest(), period=artifact.content.scope)
            metrics.update(status=status, stage=phase, pid=getpid(), request_id=delivery_request, source_request_id=origin,
                           tools=list(result.tools) if result else [call.tool for call in previous.calls] if previous else [],
                           tool_latency_ms=round(tools_ms, 3), upload_ms=upload_ms,
                           response_ms=round((perf_counter() - started) * 1000, 3),
                           llm_calls=usage.requests if usage else 0, input_tokens=usage.input_tokens if usage else None,
                           output_tokens=usage.output_tokens if usage else None)
            if failure:
                metrics["traceback"] = failure
            log.info("Telegram PDF %s", json.dumps(metrics))

    async def _typing(self, bot: Bot, user: int) -> None:
        while True:
            try:
                await ApiCalls(self.settings).run(lambda: bot.send_chat_action(chat_id=user, action=ChatAction.TYPING),
                                                  replay_safe=True, stage="send_typing")
            except TelegramError:
                pass
            await asyncio.sleep(4)

    async def _notice(self, bot: Bot, user: int, text: str) -> None:
        try:
            await self._deliver(bot, user, (text,), ApiCalls(self.settings))
        except TelegramError as error:
            log.warning("Telegram notice failed %s", error_category(error))

    @staticmethod
    async def _deliver(bot: Bot, user: int, messages: tuple[str, ...], api: ApiCalls) -> None:
        for message in messages:
            await api.run(lambda: bot.send_message(
                chat_id=user, text=message, parse_mode=None, link_preview_options=LinkPreviewOptions(is_disabled=True),
            ))
