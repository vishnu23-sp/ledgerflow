"""Evaluate natural-language requests against the live planner without generating documents."""

import argparse
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
from time import sleep

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.llm import GroqPlanner, LLMSettings
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.telegram.formatting import format_response


CASES = (
    ("assignment-payout", "How much did Zomato pay us in October, and does it match our sales?",
     ("aggregator",), ("2300066.65", "2420192.77", "1200", "2883611")),
    ("assignment-vendors", "Which vendors haven't we paid, and how much do we owe them?",
     ("payables",), ("4211215.50", "41")),
    ("assignment-outlet", "Which outlet did best last month?", ("outlets",), ("2401319",)),
    ("mixed", "What was September net sales and the closing balance of the bank?",
     ("sales", "bank"), ("14578649", "19165031.95")),
    ("comparison", "Compare revenue for October and November by net sales.",
     ("sales",), ("16375119", "14588351", "-1786768")),
    ("unseen-relative", "How much net sales was recorded yesterday?",
     ("sales",), ("423267",)),
    ("unsupported", "Which restaurant was most profitable after all expenses?", (), ()),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES])
    parser.add_argument("--output", type=Path, default=Path("outputs/final-live-agent.json"))
    options = parser.parse_args()
    registry = ToolRegistry(Path("data/processed/ledgerflow.duckdb"), Path("data/raw/restaurant_financial_data.xlsx"))
    results = []
    with GroqPlanner(LLMSettings()).client as client:
        planner = GroqPlanner(LLMSettings(), client=client)
        agent = FinancialAgent(planner, registry)
        for index, (name, question, expected_tools, expected_amounts) in enumerate(
            case for case in CASES if not options.case or case[0] in options.case
        ):
            if index:
                sleep(18)
            turn = agent.ask(question)
            values = {fact.value for section in turn.answer.sections for fact in (
                *section.facts, *(fact for row in section.rows for fact in row.facts)
            )}
            reply = format_response(turn.answer, calls=turn.calls, question=question)
            expected = {Decimal(value) for value in expected_amounts}
            status = "unsupported" if name == "unsupported" else "answered"
            item = {"case": name, "metrics": asdict(turn.metrics), "status": turn.answer.status,
                    "tool_selection_correct": set(turn.tools) == set(expected_tools),
                    "numerical_values_correct": expected <= values,
                    "evidence_correct": turn.evidence_verified and registry.validate_sources(turn.answer.sections),
                    "message_count": len(reply.messages),
                    "periods": [[str(section.start), str(section.end), str(section.baseline_start)]
                                for section in turn.answer.sections],
                    "financial_anchors": [str(value) for value in expected if value in values]}
            item["passed"] = (turn.answer.status == status and item["tool_selection_correct"]
                              and item["numerical_values_correct"] and (status == "unsupported" or item["evidence_correct"]))
            results.append(item)
            options.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(name, item["passed"], item["status"], turn.tools, turn.error_category, flush=True)


if __name__ == "__main__":
    main()
