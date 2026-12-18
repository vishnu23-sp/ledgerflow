import sys

import pytest

from ledgerflow.agents.evaluation import evaluate, main
from ledgerflow.agents.evaluation_cases import CASES
from ledgerflow.agents.tools import ToolRegistry
from test_finance_sales import DATABASE, WORKBOOK


def test_complete_offline_agent_evaluation():
    if not DATABASE.is_file() or not WORKBOOK.is_file():
        pytest.skip("Verified financial fixtures required.")
    result = evaluate(ToolRegistry(DATABASE, WORKBOOK), CASES)
    summary = result["summary"]
    assert summary["cases"] >= 40
    assert summary["passed_cases"] == summary["cases"], [case for case in result["cases"] if not case["passed"]]
    assert summary["checks"]["financial_accuracy"] == {"passed": 61, "total": 61}
    assert summary["hallucination_rate"] == 0
    assert summary["appropriate_clarification_rate"] == 1
    assert summary["input_tokens"] is None and summary["output_tokens"] is None


def test_evaluator_refuses_financial_input_as_report_destination(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluation", "--database", str(DATABASE), "--output", str(DATABASE)])
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 2
