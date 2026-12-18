"""Bounded state graph for a single financial question."""

from dataclasses import dataclass, replace
from contextlib import closing, nullcontext
from collections.abc import Callable
import logging
from itertools import batched
import re
import sqlite3
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

import duckdb
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from ledgerflow.agents.answer import Answer, CLARIFICATIONS, UNSUPPORTED, compose, invalid_arguments_message, validate_answer
from ledgerflow.agents.cancellation import TurnCancellation
from ledgerflow.agents.contracts import ReportingContext, ToolResult
from ledgerflow.agents.followups import compares_recent_periods, resolve_follow_up
from ledgerflow.agents.intent import (
    PLAN_OPERATION_LIMIT, Plan, PlanValidationError, ProposedCall, ValidatedCall, clarification_reason, explicit_days, explicit_outlet_rank,
    explicit_overdue_cash_scenario, has_stated_period, normalize_calls, restricted_question, stated_metric_diagnostic, stated_range, unresolved_date_basis,
    unsupported_outlet_profit,
)
from ledgerflow.agents.llm import GroqPlanner, Planner, PlanningError, Usage, schema_issues
from ledgerflow.agents.memory import Checkpoint, ConversationAccessError, ConversationStore, Session
from ledgerflow.agents.operations import resolve_operation
from ledgerflow.agents.tools import ToolRegistry, document_projection
from ledgerflow.reports.intent import ReportMode, report_mode


log = logging.getLogger(__name__)

_PLANNER_FAILURE_MESSAGES = {
    "authentication": "The question planner could not authenticate with Groq. Check GROQ_API_KEY and the key's access.",
    "network": "The question planner could not reach Groq. Check the network connection and try again.",
    "rate_limit": "The question planner is being rate-limited by Groq. Wait briefly, then try again.",
    "provider_configuration": "Groq rejected the configured model or request format. Check GROQ_MODEL and its structured-output support.",
    "provider_unavailable": "Groq is temporarily unavailable. Please try again shortly.",
    "invalid_plan": "The question planner returned an invalid plan. Please retry the same question.",
}


def _combined_usage(first: Usage, second: Usage) -> Usage:
    def add(left: int | None, right: int | None) -> int | None:
        return None if left is None and right is None else (left or 0) + (right or 0)

    return Usage(first.requests + second.requests, first.latency_ms + second.latency_ms,
                 add(first.input_tokens, second.input_tokens), add(first.output_tokens, second.output_tokens))


@dataclass(frozen=True)
class ExecutionRequest:
    original: str
    question: str
    format: str
    detail: ReportMode | None


class AgentState(TypedDict, total=False):
    request: ExecutionRequest
    cancellation: TurnCancellation
    replay_document: bool
    question: str
    request_id: str
    context: ReportingContext
    plan: Plan
    calls: tuple[ValidatedCall, ...]
    results: tuple[ToolResult, ...]
    executed_calls: tuple[ValidatedCall, ...]
    usage: Usage
    tool_count: int
    retry_count: int
    evidence_verified: bool
    error: str
    answer: Answer
    previous: Checkpoint | None
    earlier: Checkpoint | None
    tool_latency_ms: float
    selected_intent: str
    inherited: bool
    document_limit: bool
    document_audit: bool
    document_mode: ReportMode
    prompt: str
    plan_repaired: bool
    stage: Callable[[str], None]
    owned_request_id: str


@dataclass(frozen=True)
class ExecutionMetrics:
    request_id: str
    intent: str
    tools: tuple[str, ...]
    tool_calls: int
    llm_calls: int
    input_tokens: int | None
    output_tokens: int | None
    provider_latency_ms: float
    tool_latency_ms: float
    total_latency_ms: float
    verification: str
    error_category: str | None


@dataclass(frozen=True)
class DeferredCheckpoint:
    session: Session
    revision: int
    checkpoint: Checkpoint


@dataclass(frozen=True)
class Turn:
    request_id: str
    answer: Answer
    tools: tuple[str, ...]
    tool_calls: int
    usage: Usage
    total_latency_ms: float
    evidence_verified: bool
    retry_count: int = 0
    intent: str = "unknown"
    error_category: str | None = None
    tool_latency_ms: float = 0
    calls: tuple[ValidatedCall, ...] = ()
    deferred_checkpoint: DeferredCheckpoint | None = None
    request: ExecutionRequest | None = None

    @property
    def metrics(self) -> ExecutionMetrics:
        verification = "source_checked" if self.evidence_verified else self.answer.status
        return ExecutionMetrics(self.request_id, self.intent, self.tools, self.tool_calls, self.usage.requests,
                                self.usage.input_tokens, self.usage.output_tokens, self.usage.latency_ms,
                                self.tool_latency_ms, self.total_latency_ms, verification, self.error_category)


class FinancialAgent:
    def __init__(self, planner: Planner, registry: ToolRegistry, *, max_tool_calls: int = 10,
                 max_steps: int = 12, memory: ConversationStore | None = None, execution_seconds: float = 30):
        if not 1 <= max_tool_calls <= PLAN_OPERATION_LIMIT or not 1 <= max_steps <= 24 or not 0 < execution_seconds <= 120:
            raise ValueError("The tool call or graph step limit is outside the supported range.")
        self.planner = planner
        self.registry = registry
        self.max_tool_calls = max_tool_calls
        self.max_steps = max_steps
        self.execution_seconds = execution_seconds
        self.memory = memory
        self.catalog = Plan.catalog(registry)
        if isinstance(planner, GroqPlanner):
            planner.tool_names = tuple(registry.definitions)
        graph = StateGraph(AgentState)
        graph.add_node("understand", self._understand)
        graph.add_node("validate", self._validate)
        graph.add_node("execute", self._execute)
        graph.add_node("verify", self._verify)
        graph.add_node("answer", self._answer)
        graph.add_edge(START, "understand")
        graph.add_conditional_edges("understand", self._next("validate"), ["validate", "answer"])
        graph.add_conditional_edges("validate", self._next("execute"), ["execute", "answer"])
        graph.add_conditional_edges("execute", self._next("verify"), ["verify", "answer"])
        graph.add_edge("verify", "answer")
        graph.add_edge("answer", END)
        self.graph = graph.compile()

    @staticmethod
    def _next(node: str):
        def route(state: AgentState) -> str:
            return "answer" if "answer" in state else node
        return route

    def _understand(self, state: AgentState) -> dict:
        question = state["question"]
        if restricted_question(question):
            return {"selected_intent": "unsupported", "error": "restricted",
                    "answer": Answer(status="unsupported", message=UNSUPPORTED["restricted"])}
        if unsupported_outlet_profit(question):
            return {"selected_intent": "unsupported", "error": "profit",
                    "answer": Answer(status="unsupported", message=UNSUPPORTED["profit"])}
        if unresolved_date_basis(question):
            return {"selected_intent": "clarify", "error": "date_basis",
                    "answer": Answer(status="clarification", message=CLARIFICATIONS["date_basis"])}
        try:
            explicit_days(question)
        except PlanValidationError:
            return {"selected_intent": "clarify", "error": "invalid_date",
                    "answer": Answer(status="clarification", message=(
                        "One of those dates is invalid. Please send a valid calendar date or name the reporting month."
                    ))}
        try:
            context = self.registry.context()
        except (duckdb.Error, ValueError, OSError):
            return {"error": "database", "answer": Answer(status="error", message="The financial database is unavailable.")}
        try:
            stated_range(question, context)
        except PlanValidationError:
            return {"selected_intent": "clarify", "error": "invalid_date", "answer": Answer(status="clarification", message=(
                "One of those dates is invalid or the range ends before it starts. Please correct the date range."
            ))}
        try:
            if "previous" in state:
                previous = state["previous"]
                checkpoint = previous if previous and previous.workbook_id == context.workbook_id else None
                if state.get("replay_document"):
                    saved = (checkpoint.export_calls or checkpoint.calls) if checkpoint else ()
                    plan = Plan(intent="financial", calls=saved, include_evidence=True) if saved else Plan(intent="clarify", reason="source")
                    return {"context": context, "plan": plan, "selected_intent": plan.intent, "inherited": True}
                earlier = state.get("earlier")
                earlier = earlier if earlier and earlier.workbook_id == context.workbook_id else None
                if plan := resolve_follow_up(question, checkpoint, earlier=earlier, context=context):
                    return {"context": context, "plan": plan, "selected_intent": plan.intent, "inherited": True}
            if plan := explicit_outlet_rank(question) or explicit_overdue_cash_scenario(question):
                return {"context": context, "plan": plan, "selected_intent": plan.intent}
            prompt = Plan.instructions(self.registry, context, question, self.catalog)
            if "document_limit" in state:
                prompt += (f"\nPlan the financial content for a {state['document_mode']} document. "
                           "A topic with a supported scope can be a complete request. "
                           "For sales without a named measure use net_sales. For a list of unpaid suppliers use payables "
                           "with view outstanding_vendors. Keep the requested dates and filters. Clarify only a missing "
                           "choice that would change the financial result.")
            repaired = False
            try:
                plan, usage = self.planner.generate(prompt, question, Plan)
            except PlanningError as first:
                if not first.issues or not callable(repair := getattr(self.planner, "repair", None)):
                    raise
                log.warning("Financial plan schema %s %s", state["request_id"], first.issues)
                try:
                    plan, usage = repair(prompt, question, Plan, first.issues)
                except PlanningError as second:
                    raise PlanningError(str(second), _combined_usage(first.usage, second.usage), second.issues) from None
                usage = _combined_usage(first.usage, usage)
                repaired = True
            diagnostic = (stated_metric_diagnostic(question) if plan.reason in {None, "metric", "outside_scope"} else
                          "Use the requested relative period and the documented snapshot reference date."
                          if plan.reason == "dates" and has_stated_period(question) else None)
            if (not repaired and plan.intent in {"clarify", "unsupported"} and diagnostic
                    and callable(repair := getattr(self.planner, "repair", None))):
                log.info("Financial planner requested an already-stated parameter request_id=%s", state["request_id"])
                try:
                    fixed, extra_usage = repair(prompt, question, Plan, (diagnostic,))
                    plan = fixed
                except PlanningError as error:
                    extra_usage = error.usage
                usage = _combined_usage(usage, extra_usage)
                repaired = True
            return {"context": context, "plan": plan, "selected_intent": plan.intent,
                    "usage": usage, "retry_count": max(0, usage.requests - 1), "prompt": prompt, "plan_repaired": repaired}
        except PlanningError as error:
            if error.issues:
                log.warning("Financial planner rejected output %s %s", state["request_id"], error.issues)
            code = str(error)
            log.warning("Financial planner failed request_id=%s category=%s", state["request_id"], code)
            message = _PLANNER_FAILURE_MESSAGES.get(
                code, "The question planner failed unexpectedly. Please try again or check the service logs.",
            )
            return {"error": code, "usage": error.usage, "retry_count": max(0, error.usage.requests - 1),
                    "answer": Answer(status="error", message=message)}

    def _validate(self, state: AgentState) -> dict:
        plan = state["plan"]
        if plan.intent == "clarify":
            reason = clarification_reason(state["question"], plan.reason)
            return {"error": reason, "answer": Answer(
                status="clarification", message=CLARIFICATIONS.get(reason, CLARIFICATIONS["metric"]))}
        if plan.intent == "unsupported":
            return {"error": plan.reason or "outside_scope", "answer": Answer(
                status="unsupported", message=UNSUPPORTED.get(plan.reason, UNSUPPORTED["outside_scope"]))}
        try:
            calls = normalize_calls(self.registry, plan.calls, state["question"], state["context"], self.max_tool_calls,
                                    inherited=state.get("inherited", False))
            log.info("Financial plan validated request_id=%s tools=%s context_reused=%s", state["request_id"],
                     tuple((call.tool, tuple(sorted(call.arguments.model_fields_set)) if call.arguments else ()) for call in calls),
                     state.get("inherited", False))
            return {"calls": calls}
        except PlanValidationError as error:
            reason = str(error)
            log.warning("Financial plan validation request_id=%s category=%s", state["request_id"], reason)
            if reason == "restricted":
                return {"error": reason, "answer": Answer(status="unsupported", message=UNSUPPORTED[reason])}
            if reason in {"objectives", "dependencies"} or (reason == "dates" and has_stated_period(state["question"])):
                diagnostic = {
                    "objectives": "Include every explicit financial objective with its own date and scope.",
                    "dependencies": "Use an existing operation ID and a supported $from argument for a dependent entity or scope.",
                    "dates": "Preserve the explicit period or range in the request using the correct typed period fields.",
                }[reason]
                if repaired := self._repair_arguments(state, (diagnostic,)):
                    return repaired
                if state.get("plan_repaired") and state.get("prompt"):
                    return {"error": reason, "answer": Answer(status="error", message=_PLANNER_FAILURE_MESSAGES["invalid_plan"])}
            return {"error": reason, "answer": Answer(
                status="clarification", message=CLARIFICATIONS.get(reason, CLARIFICATIONS["metric"]))}
        except ValidationError as error:
            issues = schema_issues(error)
            log.warning("Financial tool schema %s %s", state["request_id"], issues)
            if repaired := self._repair_arguments(state, issues):
                return repaired
            if state.get("plan_repaired") and state.get("prompt"):
                return {"error": "invalid_arguments", "answer": Answer(status="error", message=_PLANNER_FAILURE_MESSAGES["invalid_plan"])}
            return {"error": "invalid_arguments", "answer": Answer(
                status="clarification", message=invalid_arguments_message(error))}
        except (duckdb.Error, OSError):
            return {"error": "database", "answer": Answer(status="error", message="The financial database is unavailable.")}

    def _repair_arguments(self, state: AgentState, issues: tuple[str, ...]) -> dict | None:
        repair = getattr(self.planner, "repair", None)
        if not callable(repair) or not state.get("prompt") or state.get("plan_repaired"):
            return None
        state["plan_repaired"] = True
        try:
            fixed, usage = repair(state["prompt"], state["question"], Plan, issues)
        except PlanningError as failure:
            total = _combined_usage(state["usage"], failure.usage)
            code = str(failure)
            log.warning("Financial repair failed request_id=%s category=%s issues=%s", state["request_id"], code, failure.issues)
            return {"error": code, "usage": total, "retry_count": total.requests - 1,
                    "answer": Answer(status="error", message=_PLANNER_FAILURE_MESSAGES.get(code, _PLANNER_FAILURE_MESSAGES["invalid_plan"]))}
        total = _combined_usage(state["usage"], usage)
        updated = {"plan": fixed, "plan_repaired": True, "usage": total, "retry_count": total.requests - 1,
                   "selected_intent": fixed.intent}
        state.update(updated)
        return {**updated, **self._validate(state)}

    def _execute(self, state: AgentState) -> dict:
        if progress := state.get("stage"):
            progress("executing")
        results = {}
        operations = {}
        verified_ids = set()
        required_ids = {key for call in state["calls"] for key in call.depends_on}
        count = 0
        start = perf_counter()
        for batch in batched(state["calls"], 3):
            for operation in batch:
                if (gate := state.get("cancellation")) and gate.cancelled:
                    return {"tool_count": count, "error": "cancelled",
                            "answer": Answer(status="error", message="The request was cancelled.")}
                call = operation
                if not set(call.depends_on) <= verified_ids:
                    result = ToolResult(status="failed", title="A prerequisite operation could not be verified.")
                elif perf_counter() - start >= self.execution_seconds:
                    result = ToolResult(status="failed", title=CLARIFICATIONS["limit"])
                else:
                    try:
                        call = resolve_operation(self.registry, operation, operations)
                        key = call.key()
                        if key in results:
                            original, result = results[key]
                            objectives = tuple(dict.fromkeys(filter(None, (original.objective, call.objective))))
                            if objectives:
                                results[key] = (replace(original, objective=" · ".join(objectives)), result)
                        elif count >= self.max_tool_calls:
                            result = ToolResult(status="failed", title=CLARIFICATIONS["limit"])
                        else:
                            projection = (document_projection(state["document_limit"], mode=state["document_mode"])
                                          if "document_limit" in state else nullcontext())
                            count += 1
                            with projection:
                                raw = self.registry.tools[call.tool].invoke(call.arguments.model_dump())
                            result = ToolResult.model_validate(raw)
                    except (KeyError, TypeError, ValueError, duckdb.Error, OSError):
                        if len(state["calls"]) == 1:
                            return {"tool_count": count, "error": "tool_contract",
                                    "tool_latency_ms": (perf_counter() - start) * 1000,
                                    "answer": Answer(status="error", message="A financial tool returned an unusable result.")}
                        result = ToolResult(status="failed", title="An operation or its resolved arguments could not be verified.")
                key = call.key() if result.status in {"ok", "empty"} else (call.key(), operation.operation_id)
                results.setdefault(key, (call, result))
                operations[operation.operation_id] = (call, result)
                if operation.operation_id in required_ids and self._verified(((call, result),)):
                    verified_ids.add(operation.operation_id)
        executed = tuple(results.values())
        return {"results": tuple(result for _, result in executed),
                "executed_calls": tuple(call for call, _ in executed), "tool_count": count,
                "tool_latency_ms": (perf_counter() - start) * 1000}

    def _verified(self, operations: tuple[tuple[ValidatedCall, ToolResult], ...]) -> bool:
        if any(result.status not in {"ok", "empty"} or result.verification == "verification_failed"
               or call.arguments is None for call, result in operations):
            return False
        try:
            return (self.registry.validate_sources(result for _, result in operations)
                    and self.registry.validate_result_scope(tuple((call.tool, call.arguments) for call, _ in operations),
                                                            tuple(result for _, result in operations)))
        except (duckdb.Error, ValueError, OSError):
            return False

    def _verify(self, state: AgentState) -> dict:
        if progress := state.get("stage"):
            progress("verifying")
        results = state["results"]
        calls = state["executed_calls"]
        include_evidence = state["plan"].include_evidence or bool(re.search(
            r"\b(?:with|include|show|provide|cite)\s+(?:the\s+)?(?:supporting\s+)?(?:evidence|citations|sources)\b",
            state["question"], re.I,
        ))
        answer = compose(results, include_evidence)
        if answer.status != "answered":
            completed = tuple((call, result) for call, result in zip(calls, results, strict=True)
                              if result.status in {"ok", "empty"} and result.verification != "verification_failed")
            if completed and self._verified(completed):
                missing = tuple(f"{call.tool} ({result.title})"
                                for call, result in zip(calls, results, strict=True) if (call, result) not in completed)
                return {"answer": Answer(status="partial", message="Only part of this request could be verified. "
                                         "Missing sections: " + "; ".join(missing),
                                         sections=tuple(result for _, result in completed),
                                         show_evidence=include_evidence),
                        "calls": tuple(call for call, _ in completed), "error": "partial_result"}
            unavailable = tuple(result for result in results if result.status == "unavailable")
            if unavailable and all(result.status == "unavailable" or
                                   result.title == "A prerequisite operation could not be verified." for result in results):
                return {"answer": compose(unavailable, False), "error": "coverage"}
            errors = {"error": "tool_failure", "clarification": "invalid_arguments", "unavailable": "coverage"}
            return {"answer": answer, "error": errors[answer.status]}
        verified = validate_answer(answer, results, include_evidence) and self._verified(
            tuple(zip(calls, results, strict=True))
        )
        if not verified:
            return {"error": "answer_verification", "evidence_verified": False, "answer": Answer(
                status="error", message="The financial answer could not be verified against its source evidence.",
            )}
        return {"evidence_verified": True, "answer": answer, "calls": calls}

    @staticmethod
    def _answer(state: AgentState) -> dict:
        return {"answer": state["answer"]}

    @staticmethod
    def _checkpoint(state: AgentState) -> Checkpoint:
        answer = state["answer"]
        context, plan = state.get("context"), state.get("plan")
        calls = ()
        export_calls = ()
        partial_selection = False
        if state.get("evidence_verified"):
            export_calls = tuple(ProposedCall(tool=call.tool, objective=call.objective, arguments=call.arguments.model_dump(mode="json",
                                 exclude_defaults=True, exclude_none=True)) for call in state.get("calls", ()))
        if state.get("evidence_verified") and any(item.record_count for item in answer.sections):
            candidates = state.get("calls", ())
            calls = tuple(saved for call, saved in zip(candidates, export_calls, strict=True)
                          if call.tool not in {"source", "verify"} and getattr(call.arguments, "scenario", None) != "manual")
            for call, section in zip(candidates, answer.sections, strict=True):
                if call.tool != "payables":
                    continue
                view = call.arguments.view
                count = next((item.value for item in section.facts
                              if item.label == "Vendors with outstanding balances"), None)
                partial_selection |= view in {"invoices", "payment_evidence", "groups"} or (
                    view == "outstanding_vendors" and (count is None or len(section.rows) < count)
                )
        return Checkpoint(workbook_id=context.workbook_id if context else None,
                          intent=plan.intent if plan else "unknown", status=answer.status, calls=calls,
                          partial_selection=partial_selection, request_id=state.get("owned_request_id"), export_calls=export_calls)

    def commit_delivered(self, pending: DeferredCheckpoint) -> None:
        if self.memory is None:
            raise ConversationAccessError("Conversation is unavailable.")
        self.memory.append(pending.session, pending.revision, pending.checkpoint)

    def ask(self, question: str, *, request_id: str | None = None, session: Session | None = None,
            cancellation: TurnCancellation | None = None, document: bool = False, document_mode: ReportMode | None = None,
            defer_commit: bool = False, stage: Callable[[str], None] | None = None,
            replay_document: bool = False, original_question: str | None = None) -> Turn:
        started = perf_counter()
        identifier = request_id or str(uuid4())
        question = question.strip()
        if not question or len(question) > 2000:
            reply = Answer(status="clarification", message="Enter a financial question of 1 to 2,000 characters.")
            return Turn(identifier, reply, (), 0, Usage(0, 0), (perf_counter() - started) * 1000, False,
                        intent="clarify", error_category="invalid_input")
        request = ExecutionRequest(original_question or question, question, "pdf" if document else "text",
                                   (document_mode or report_mode(question)) if document else None)
        initial = {"question": question, "request_id": identifier, "request": request}
        if cancellation:
            initial["cancellation"] = cancellation
        if request_id and session:
            initial["owned_request_id"] = request_id
        if stage:
            initial["stage"] = stage
        if document:
            initial["document_limit"] = bool(re.search(r"\b(?:top|first|last|next|limit(?: to)?)\s+\d+\b", question, re.I))
            initial["document_mode"] = document_mode or report_mode(question)
            initial["replay_document"] = replay_document
        state = {}
        deferred = None
        try:
            if session is not None:
                if self.memory is None:
                    raise ConversationAccessError("Conversation is unavailable.")
                revision, initial["previous"] = self.memory.latest(session)
                if compares_recent_periods(question):
                    initial["earlier"] = self.memory.previous(session, revision)
            # External tracing could send tool arguments or source-derived results to a third party.
            with tracing_context(enabled=False):
                stream = self.graph.stream(initial, {"recursion_limit": self.max_steps}, stream_mode="values")
                with closing(stream):
                    for state in stream:
                        if cancellation and cancellation.cancelled:
                            break
            if cancellation and not cancellation.finish():
                state.update(error="cancelled", evidence_verified=False,
                             answer=Answer(status="error", message="The request was cancelled."))
            elif session is not None and state["answer"].status == "answered":
                pending = DeferredCheckpoint(session, revision, self._checkpoint(state))
                if document or defer_commit:
                    deferred = pending
                else:
                    self.commit_delivered(pending)
        except GraphRecursionError:
            state.update(error="execution_limit", evidence_verified=False,
                         answer=Answer(status="error", message="The financial request exceeded the execution limit."))
        except (ConversationAccessError, sqlite3.Error, ValidationError):
            state.update(error="conversation", evidence_verified=False, answer=Answer(status="error", message=(
                "The conversation is unavailable or changed during this request. Please retry."
            )))
        calls = state.get("calls", ())
        return Turn(identifier, state["answer"], tuple(call.tool for call in calls),
                    state.get("tool_count", 0), state.get("usage", Usage(0, 0)),
                    (perf_counter() - started) * 1000, state.get("evidence_verified", False),
                    state.get("retry_count", 0), state.get("selected_intent", "unknown"), state.get("error"),
                    state.get("tool_latency_ms", 0), calls, deferred, request)
