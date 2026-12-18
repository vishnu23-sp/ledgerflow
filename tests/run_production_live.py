"""Opt-in live Groq report evaluation. Run from the workspace with uv."""

from dataclasses import asdict
from datetime import date
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import sleep

import pymupdf
from openpyxl import load_workbook

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import Reports


def main():
    outputs = Path("outputs").resolve()
    outputs.mkdir(exist_ok=True)
    workbook = Path("data/raw/restaurant_financial_data.xlsx").resolve()
    database = Path("data/processed/ledgerflow.duckdb").resolve()
    registry = ToolRegistry(database, workbook)
    settings = LLMSettings()
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = iter(book["Daily sales"].values)
        headers = next(rows)
        day, outlet, revenue = map(headers.index, ("Date", "Outlet", "Net sales"))
        sales = [(row[day].date(), row[outlet], Decimal(str(row[revenue]))) for row in rows if row[day]]
    finally:
        book.close()

    def total(first, last, location=None):
        return sum(value for day, outlet, value in sales if first <= day <= last and (not location or location == outlet))

    cases = (
        ("comparison-text", "Compare October and November sales.", ("sales",), (10, 11), None),
        ("comparison-pdf", "Compare October and November sales and send me a PDF.", ("sales",), (10, 11), None),
        ("september-pdf", "Please create a PDF of net sales for September.", ("sales",), (9,), None),
        ("nonadjacent-pdf", "Compare September and November net sales as a PDF.", ("sales",), (9, 11), None),
        ("scoped-outlet-pdf", "Generate a PDF report on net sales at Koramangala between September 10 and September 18.",
         ("sales",), (9,), "Koramangala"),
        ("two-platforms-pdf", "Compare Zomato and Swiggy payouts by payout date in October as a PDF.",
         ("aggregator", "aggregator"), (10,), None),
        ("combined-pdf", "Create a detailed PDF showing September net sales and the closing bank balance across all available periods.",
         ("sales", "bank"), (9,), None),
    )
    results = []
    artifact_dir = outputs / "production-reliability-reports"
    artifact_dir.mkdir(exist_ok=True)
    prior_directory = Path.cwd()
    planner = GroqPlanner(settings)
    with TemporaryDirectory(dir=outputs) as isolated, planner.client:
        try:
            os.chdir(isolated)
            assert not any(Path(path).exists() for path in ("outputs/report-samples", "outputs/report-remediation-final"))
            agent = FinancialAgent(planner, registry)
            for index, (name, question, expected_tools, months, location) in enumerate(cases):
                if index:
                    sleep(4)
                request = parse_report_request(question)
                query = request.question if request else question
                turn = agent.ask(query, document=bool(request), document_mode=request.presentation if request else None)
                record = {"case": name, "expected_tools": expected_tools, "status": turn.answer.status,
                          "scope": [], "document_requested": bool(request), "metrics": asdict(turn.metrics)}
                record["tools_match"] = sorted(turn.tools) == sorted(expected_tools)
                record["evidence_match"] = turn.evidence_verified and registry.validate_sources(turn.answer.sections)
                record["scope_match"] = record["financial_match"] = False
                for call, section in zip(turn.calls, turn.answer.sections):
                    record["scope"].append({"tool": call.tool, "dates": [str(section.start), str(section.end)],
                                            "filters": list(section.filters), "evidence_rows": section.evidence_count})
                if record["tools_match"] and record["evidence_match"]:
                    if expected_tools[0] == "sales":
                        section = next(section for call, section in zip(turn.calls, turn.answer.sections) if call.tool == "sales")
                        call = next(call for call in turn.calls if call.tool == "sales")
                        first, last = ((date(2026, 9, 10), date(2026, 9, 18)) if location else
                                       (date(2026, months[-1], 1), date(2026, months[-1], 31 if months[-1] == 10 else 30)))
                        expected = total(first, last, location)
                        values = {fact.value for fact in section.facts if fact.unit == "money"}
                        record["scope_match"] = (section.start, section.end) == (first, last)
                        if location:
                            record["scope_match"] &= dict(section.filters).get("outlets") == (location,)
                        if len(months) == 2:
                            baseline = total(date(2026, months[0], 1), date(2026, months[0], 31 if months[0] == 10 else 30))
                            actual = call.arguments.baseline
                            record["scope_match"] &= bool(actual and actual.resolve(registry.context())[0].start.month == months[0])
                            record["financial_match"] = {baseline, expected, expected - baseline} <= values
                        else:
                            record["financial_match"] = expected in values
                        if "bank" in expected_tools:
                            bank = next(section for call, section in zip(turn.calls, turn.answer.sections) if call.tool == "bank")
                            record["financial_match"] &= any(fact.label == "Closing balance" and fact.value == Decimal("19165031.95")
                                                             for row in bank.rows for fact in row.facts)
                    else:
                        filters = {tuple(dict(section.filters).get("platforms", ())) for section in turn.answer.sections}
                        record["scope_match"] = filters == {("zomato",), ("swiggy",)} and all(
                            (section.start, section.end) == (date(2026, 10, 1), date(2026, 10, 31))
                            and dict(section.filters).get("date_basis") == ("payout_date",) for section in turn.answer.sections
                        )
                        record["financial_match"] = any(fact.value == Decimal("2300066.65") for section in
                                                        turn.answer.sections for fact in section.facts)
                nonempty = False
                if request and record["scope_match"] and record["financial_match"]:
                    artifact = Reports(registry).make(turn.answer, turn.calls, query, request.presentation, source_request_id=turn.request_id)
                    path = artifact_dir / artifact.filename
                    path.write_bytes(artifact.pdf)
                    with pymupdf.open(stream=artifact.pdf, filetype="pdf") as pdf:
                        binding = pdf.metadata["keywords"] == turn.request_id
                        pages = len(pdf)
                        nonempty = all(page.get_text().strip() for page in pdf)
                    record["report"] = {"path": path.name, "id": str(artifact.content.identifier),
                                        "generated_at": artifact.content.generated_at.isoformat(),
                                        "sha256": sha256(artifact.pdf).hexdigest(), "source_request_match": binding,
                                        "scope": artifact.content.scope, "pages": pages, "nonempty": nonempty,
                                        "metrics": asdict(artifact.metrics)}
                document_ok = request is None or record.get("report", {}).get("source_request_match", False) and nonempty
                record["passed"] = all((record["tools_match"], record["evidence_match"], record["scope_match"],
                                        record["financial_match"], document_ok))
                results.append(record)
                print(f"{name}: {record['passed']} ({turn.error_category or turn.answer.status})", flush=True)
        finally:
            os.chdir(prior_directory)
    summary = {"model": settings.model, "sample_paths_available": False, "cases": len(results),
               "passed": sum(item["passed"] for item in results),
               "llm_calls": sum(item["metrics"]["llm_calls"] for item in results),
               "tokens": sum((item["metrics"]["input_tokens"] or 0) + (item["metrics"]["output_tokens"] or 0) for item in results),
               "mean_agent_ms": mean(item["metrics"]["total_latency_ms"] for item in results), "results": results}
    (outputs / "production-live-report-holdout.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return int(summary["passed"] != summary["cases"])


if __name__ == "__main__":
    raise SystemExit(main())
