from decimal import Decimal

import pytest

from ledgerflow.agents.graph import FinancialAgent
from ledgerflow.agents.tools import ToolRegistry
from test_agent_workflow import ScriptedPlanner, call, facts, month
from test_finance_sales import DATABASE, WORKBOOK


@pytest.fixture(scope="module")
def registry():
    if not DATABASE.is_file() or not WORKBOOK.is_file():
        pytest.skip("Verified financial fixtures required.")
    return ToolRegistry(DATABASE, WORKBOOK)


def test_multiple_sales_metrics_share_the_same_period_and_source(registry):
    result = registry.invoke("sales", {"period": month(10), "metrics": ["gross_sales", "net_sales", "gst_collected"]})
    assert facts(result) == {"Gross sales": Decimal("17498579"), "Net sales": Decimal("16375119"),
                             "Gst collected": Decimal("818755.95")}
    assert registry.validate_sources([result])


def test_multi_metric_period_comparison_and_grouped_channel_ranking(registry):
    compare = registry.invoke("sales", {"period": month(11), "baseline": month(10), "metrics": ["orders", "net_sales"]})
    assert facts(compare)["Baseline orders"] == 33610
    assert facts(compare)["Net sales change"] == Decimal("-1786768")
    group = registry.invoke("sales", {"group": "channel", "order": "highest",
                                     "metrics": ["net_sales", "orders"]})
    assert group.rows[0].label.casefold() == "dine-in"
    assert facts(group.rows[0])["Net sales"] == Decimal("19066155")


def test_category_breakdown_reconciles_to_verified_payable_control(registry):
    result = registry.invoke("payables", {"view": "groups", "group_by": "vendor_category", "limit": 50})
    assert len(result.rows) >= 2
    assert sum(facts(row)["Outstanding"] for row in result.rows) == Decimal("4211215.50")
    assert registry.validate_sources([result])


@pytest.mark.parametrize("disallowed", ["execute_sql", "read_file", "load_extension", "write_database"])
def test_unregistered_operation_blocks_entire_plan(registry, disallowed):
    agent = FinancialAgent(ScriptedPlanner(call("sales"), call(disallowed)), registry)
    turn = agent.ask("Report sales and perform an administrative operation.")
    assert turn.answer.status == "unsupported"
    assert turn.tool_calls == 0 and not turn.answer.sections


def test_argument_bounds_validate_before_querying(registry):
    assert registry.invoke("sales", {"limit": 10000}).status == "invalid"
    assert registry.invoke("sales", {"metric": "raw_bank_account_number"}).status == "invalid"
    assert registry.invoke("sales", {"sql": "arbitrary request"}).status == "invalid"
    assert registry.invoke("payables", {"view": "groups", "group_by": "confidential_field"}).status == "invalid"
