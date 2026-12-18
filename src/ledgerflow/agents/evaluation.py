"""Run reproducible offline and representative live agent evaluations."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from pydantic import ValidationError

from ledgerflow.agents.contracts import Period, ReportingContext, ToolResult
from ledgerflow.agents.evaluation_cases import CASES, Case, Step
from ledgerflow.agents.graph import FinancialAgent, Turn
from ledgerflow.agents.intent import PlanValidationError, ValidatedCall, normalize_calls
from ledgerflow.agents.llm import GroqPlanner, LLMSettings, Planner, PlanningError, Usage
from ledgerflow.agents.memory import ConversationStore
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.finance.verification import verify_calculations


class OfflinePlanner:
    def __init__(self):
        self.step: Step | None = None

    def generate(self, _instructions, _question, schema):
        if not self.step or self.step.plan is None:
            raise PlanningError("unexpected_planner_call", Usage(1, 0))
        if self.step.fault == "rate_limit":
            raise PlanningError("rate_limit", Usage(1, 0))
        return schema.model_validate(self.step.plan.model_dump()), Usage(1, 0)


class FailedTool:
    def invoke(self, _arguments) -> dict:
        return ToolResult(status="failed", title="Simulated tool outage").model_dump(mode="json")


def _argument_value(value, context: ReportingContext):
    return value.resolve(context)[0] if isinstance(value, Period) else value


def _same_arguments(actual: ValidatedCall, expected: ValidatedCall, context: ReportingContext) -> bool:
    scope_fields = {
        "period", "baseline", "outlets", "vendors", "channels", "platforms", "account", "direction", "category",
        "as_of", "vendor_categories", "invoice_categories", "invoice_statuses", "payment_statuses",
    }
    selected = expected.arguments.model_fields_set | (scope_fields & expected.arguments.model_dump().keys())
    return actual.tool == expected.tool and all(
        _argument_value(getattr(actual.arguments, name), context) ==
        _argument_value(getattr(expected.arguments, name), context)
        for name in selected
    )


def _expected_intent(spec: Step) -> str:
    if spec.error == "invalid_date":
        return "clarify"
    if spec.plan:
        return spec.plan.intent
    return "clarify" if spec.status == "clarification" else "financial"


def _financial_claims(turn: Turn, spec: Step) -> tuple[dict[str, bool], bool]:
    facts = {}
    for section in turn.answer.sections:
        for fact in section.facts:
            facts.setdefault(fact.label.casefold(), fact.value)
        rows = [row for row in section.rows if spec.row is None or row.label.casefold() == spec.row.casefold()]
        # Without an explicitly requested row, use the first ranked row or the first applicable balance.
        for row in rows:
            for fact in row.facts:
                facts.setdefault(fact.label.casefold(), fact.value)
    checks = {}
    hallucination = False
    for label, wanted in spec.expected.items():
        key = label.casefold()
        exact = (facts.get(key) is None if wanted == "unavailable" else facts.get(key) == Decimal(wanted))
        checks[label] = key in facts and exact
        if key in facts and facts[key] is not None and not exact:
            hallucination = True
    if spec.status != "answered" and any(fact.value is not None for section in turn.answer.sections
                                         for fact in (*section.facts, *(fact for row in section.rows for fact in row.facts))):
        hallucination = True
    return checks, hallucination


def _score(spec: Step, turn: Turn, context: ReportingContext, registry: ToolRegistry) -> dict:
    outcomes = defaultdict(list)
    outcomes["outcome"].append(turn.answer.status == spec.status)
    if spec.fault is None:
        outcomes["intent"].append(turn.intent == _expected_intent(spec))
    if spec.error:
        outcomes["error_handling"].append(turn.error_category == spec.error)
    if spec.status == "clarification":
        outcomes["appropriate_clarification"].append(turn.answer.status == "clarification" and not turn.answer.sections)
    if spec.status == "unsupported":
        outcomes["unsupported_handling"].append(turn.answer.status == "unsupported" and turn.tool_calls == 0)
    if spec.fault is None:
        outcomes["tool_selection"].append(sorted(turn.tools) == sorted(call.tool for call in spec.tool_calls))
    if spec.tool_calls:
        expected = list(normalize_calls(registry, spec.tool_calls, spec.question, context, 8, inherited=spec.follow_up))
        actual = list(turn.calls)
        for call in expected:
            match = next((candidate for candidate in actual if _same_arguments(candidate, call, context)), None)
            outcomes["tool_arguments"].append(match is not None)
            if match is not None:
                actual.remove(match)
    if spec.row:
        outcomes["result_entity"].append(any(
            section.rows and section.rows[0].label.casefold() == spec.row.casefold()
            for section in turn.answer.sections
        ))
    value_checks, hallucination = _financial_claims(turn, spec)
    outcomes["financial_accuracy"].extend(value_checks.values())
    comparable_scope = all(outcomes["tool_selection"]) and all(outcomes["tool_arguments"])
    outcomes["hallucination_free"].append(not (hallucination and (comparable_scope or spec.status != "answered")))
    if spec.status == "answered" and (not spec.expected or any(value != "unavailable" for value in spec.expected.values())):
        outcomes["citation_accuracy"].append(turn.evidence_verified and all(
            section.evidence for section in turn.answer.sections
        ) and bool(turn.answer.sections))
    if spec.evidence:
        outcomes["evidence_requested"].append(turn.answer.show_evidence and turn.evidence_verified)
    if spec.follow_up:
        outcomes["follow_up"].append(turn.usage.requests == 0 and all(all(items) for items in outcomes.values()))
    return {"passed": all(all(items) for items in outcomes.values()), "checks": dict(outcomes),
            "financial_checks": value_checks, "status": turn.answer.status, "metrics": asdict(turn.metrics)}


def _summarize(results: list[dict], *, live: bool) -> dict:
    totals = defaultdict(list)
    turns = [turn for item in results for turn in item["turns"]]
    for turn in turns:
        for name, checks in turn["checks"].items():
            totals[name].extend(checks)
    metrics = [turn["metrics"] for turn in turns]

    def mean(field: str) -> float:
        return round(sum(item[field] for item in metrics) / len(metrics), 3)

    def ratio(metric: str, *, reverse: bool = False) -> float | None:
        observations = totals[metric]
        if not observations:
            return None
        passed = sum(observations)
        return (len(observations) - passed if reverse else passed) / len(observations)

    return {
        "cases": len(results), "passed_cases": sum(item["passed"] for item in results),
        "turns": len(turns), "passed_turns": sum(turn["passed"] for turn in turns),
        "checks": {name: {"passed": sum(values), "total": len(values)} for name, values in totals.items()},
        "hallucination_rate": ratio("hallucination_free", reverse=True),
        "appropriate_clarification_rate": ratio("appropriate_clarification"),
        "model_requests": sum(item["llm_calls"] for item in metrics),
        "average_model_requests": mean("llm_calls"),
        "input_tokens": sum(item["input_tokens"] or 0 for item in metrics) if live else None,
        "output_tokens": sum(item["output_tokens"] or 0 for item in metrics) if live else None,
        "responses_with_token_usage": sum(item["input_tokens"] is not None for item in metrics),
        "mean_total_latency_ms": mean("total_latency_ms"),
        "mean_tool_latency_ms": mean("tool_latency_ms"),
    }


def evaluate(registry: ToolRegistry, cases: tuple[Case, ...], planner: Planner | None = None,
             *, minimum_request_interval: float = 0) -> dict:
    if not cases or (planner is not None and any(spec.fault for case in cases for spec in case.steps)):
        raise ValueError("Supply evaluation cases. Fault injection belongs in offline evaluation.")
    offline = OfflinePlanner()
    context = registry.context()
    results = []
    next_live_turn = 0.0
    with TemporaryDirectory(prefix="ledgerflow-eval-") as scratch:
        memory = ConversationStore(Path(scratch) / "evaluation.sqlite3")
        agent = FinancialAgent(planner or offline, registry, memory=memory)
        for case in cases:
            session = memory.create()
            turns = []
            for spec in case.steps:
                offline.step = spec
                if planner is not None and not spec.follow_up:
                    delay = next_live_turn - monotonic()
                    if delay > 0:
                        sleep(delay)
                fail = nullcontext()
                if spec.fault == "tool_failure":
                    fail = patch.dict(registry.tools, {spec.plan.calls[0].tool: FailedTool()})
                with fail:
                    result = agent.ask(spec.question, session=session)
                if planner is not None and result.usage.requests:
                    next_live_turn = monotonic() + minimum_request_interval
                turns.append(_score(spec, result, context, registry))
            results.append({"case": case.name, "passed": all(turn["passed"] for turn in turns), "turns": turns})
    return {"mode": "live" if planner is not None else "offline", "summary": _summarize(results, live=planner is not None),
            "cases": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--case", action="append", help="Run selected case IDs only.")
    parser.add_argument("--workbook", type=Path, default=Path("data/raw/restaurant_financial_data.xlsx"))
    parser.add_argument("--database", type=Path, default=Path("data/processed/ledgerflow.duckdb"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pace-seconds", type=float, default=0, help="Delay between live provider turns, outside measured latency.")
    args = parser.parse_args()
    live = args.mode == "live"
    cases = tuple(case for case in CASES if case.name in args.case) if args.case else tuple(
        case for case in CASES if not live or case.live
    )
    if not cases or (args.case and len(cases) != len(set(args.case))) or not 0 <= args.pace_seconds <= 60:
        parser.error("Choose valid evaluation case IDs.")
    output = args.output or Path("outputs") / f"agent-evaluation-{args.mode}.json"
    for source in (args.workbook, args.database):
        if output.resolve() == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            parser.error("The report output must be separate from the workbook and financial database.")
    verification = verify_calculations(args.workbook, args.database)
    if not verification.verified:
        print("The independent workbook controls failed. Evaluation stopped.")
        return 2
    registry = ToolRegistry(args.database, args.workbook)
    if live:
        try:
            settings = LLMSettings()
        except ValidationError:
            print("Groq configuration is unavailable for live evaluation.")
            return 2
        planner = GroqPlanner(settings)
        with planner.client:
            result = evaluate(registry, cases, planner, minimum_request_interval=args.pace_seconds)
    else:
        result = evaluate(registry, cases)
    result["independent_workbook_checks"] = len(verification.checks)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    failures = [case["case"] for case in result["cases"] if not case["passed"]]
    if failures:
        print("Failed cases · " + ", ".join(failures))
    print(f"Report written to {output}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
