"""Opt-in live evaluation against the configured Groq model and verified workbook."""

from dataclasses import asdict
from datetime import date
from decimal import Decimal
import argparse
import hashlib
import json
from pathlib import Path
from time import sleep

import pymupdf

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.reports.intent import parse_report_request
from ledgerflow.reports.service import Reports


CASES = (
    ("supplier-and-bank", "Create one PDF with outstanding vendor payments and the current bank balance.",
     {"payables": None, "bank": None}, ("42,11,215.50", "1,91,65,031.95")),
    ("outlet-sales-detail", "Generate a detailed Whitefield sales PDF for October 5 to October 19 2026.",
     {"sales": "2026-10-05"}, ("Whitefield", "Daily sales", "Sales by channel", "Orders")),
    ("different-periods", "In a PDF, show October net sales at Whitefield and November bank credits.",
     {"sales": "2026-10-01", "bank": "2026-11-01"}, ("Whitefield", "Posted credits")),
    ("three-sections", "Make a PDF with September net sales, overdue invoice balances, and workbook control verification.",
     {"sales": "2026-09-01", "ageing": None, "verify": None}, ("1,45,78,649.00", "18,60,082.70", "Checks matched - 36")),
    ("comparison-and-settlements", "Export a PDF comparing October and November net sales plus October Zomato payout reconciliation.",
     {"sales": "2026-11-01", "aggregator": "2026-10-01"}, ("1,63,75,119.00", "1,45,88,351.00", "Aggregator payouts!")),
    ("tender-and-ranking", "Create a detailed PDF with November outlet ranking and October cash and UPI variances.",
     {"outlets": "2026-11-01", "tender_variance": "2026-10-01"}, ("24,01,319.00", "Cash-UPI variance!")),
    ("dependent-evidence", "Create a PDF for September net sales, then add a separate source lookup using citations from that sales result.",
     {"sales": "2026-09-01", "source": None}, ("1,45,78,649.00", "Workbook source evidence")),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    parser.add_argument("--output", type=Path, default=Path("outputs/multitool-live-holdouts.json"))
    options = parser.parse_args()
    output = Path("outputs/multitool-live-reports")
    output.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry(Path("data/processed/ledgerflow.duckdb"), Path("data/raw/restaurant_financial_data.xlsx"))
    settings = LLMSettings()
    planner = GroqPlanner(settings)
    agent = FinancialAgent(planner, registry)
    reports = Reports(registry)
    result = []
    with planner.client:
        for index, (name, question, expected, anchors) in enumerate(
            case for case in CASES if not options.case or case[0] in options.case
        ):
            if index:
                sleep(15)
            request = parse_report_request(question)
            query = request.question if request else question
            mode = request.presentation if request else "executive"
            turn = agent.ask(query, document=True, document_mode=mode)
            item = {"case": name, "mode": mode, "status": turn.answer.status, "metrics": asdict(turn.metrics),
                    "requested_objectives": list(expected), "verified_sections": list(turn.tools)}
            sections = dict(zip(turn.tools, turn.answer.sections))
            item["objective_coverage"] = len(set(sections) & set(expected))
            item["tool_selection"] = set(sections) == set(expected) and len(turn.tools) == len(expected)
            item["parameter_accuracy"] = item["tool_selection"] and all(
                selected is None or sections[tool].start == date.fromisoformat(selected) for tool, selected in expected.items()
            )
            if name == "outlet-sales-detail" and "sales" in sections:
                item["parameter_accuracy"] &= sections["sales"].end == date(2026, 10, 19)
                item["parameter_accuracy"] &= dict(sections["sales"].filters).get("outlets") == ("Whitefield",)
            item["evidence_accuracy"] = bool(turn.evidence_verified and registry.validate_sources(turn.answer.sections))
            if turn.evidence_verified:
                try:
                    artifact = reports.make(turn.answer, turn.calls, question, mode, source_request_id=turn.request_id)
                    with pymupdf.open(stream=artifact.pdf, filetype="pdf") as document:
                        body = " ".join(" ".join(page.get_text().split()) for page in document)
                        item["pages"] = len(document)
                    item["financial_accuracy"] = all(anchor in body for anchor in anchors)
                    item["report_completeness"] = body.count("Verification status:") == len(expected)
                    if name == "outlet-sales-detail":
                        rows = sections["sales"].rows
                        item["report_completeness"] &= {"Daily sales", "Sales by channel"} <= {row.document_role for row in rows}
                        item["report_completeness"] &= any(fact.label == "Orders" and isinstance(fact.value, (int, Decimal))
                                                          for fact in sections["sales"].facts)
                    if name == "dependent-evidence":
                        item["report_completeness"] &= set(sections["source"].evidence) <= set(sections["sales"].evidence)
                    path = output / artifact.filename
                    path.write_bytes(artifact.pdf)
                    item["file"] = str(path)
                    item["sha256"] = hashlib.sha256(artifact.pdf).hexdigest()
                    item["report_metrics"] = asdict(artifact.metrics)
                except (ValueError, KeyError) as error:
                    item["report_error"] = type(error).__name__
            item["passed"] = all(item.get(check) for check in (
                "tool_selection", "parameter_accuracy", "evidence_accuracy", "financial_accuracy", "report_completeness",
            ))
            result.append(item)
            print(name, item["passed"], item["status"], item["verified_sections"], turn.error_category, flush=True)
    options.output.write_text(
        json.dumps({"model": settings.model, "cases": result}, indent=2), encoding="utf-8"
    )
    return 0 if all(item["passed"] for item in result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
