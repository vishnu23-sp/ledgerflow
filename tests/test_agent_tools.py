from datetime import date
from decimal import Decimal
from hashlib import sha256

import duckdb
import pytest

from ledgerflow.agents.contracts import Period, ReportingContext, ToolResult
from ledgerflow.agents.tools import ToolRegistry
from ledgerflow.finance.common import open_finance
from test_finance_sales import DATABASE, WORKBOOK


@pytest.fixture(scope="module")
def registry():
    if not DATABASE.is_file() or not WORKBOOK.is_file():
        pytest.skip("Verified financial fixtures are unavailable.")
    return ToolRegistry(DATABASE, WORKBOOK)


@pytest.mark.parametrize(("name", "arguments"), [
    ("sales", {"period": {"kind": "month", "month": 9}}),
    ("outlets", {"order": "lowest", "leaders_only": True}),
    ("aggregator", {"platforms": ["zomato"], "view": "by_outlet"}),
    ("payables", {"view": "outstanding_vendors", "limit": 50}),
    ("ageing", {"view": "buckets"}),
    ("bank", {"direction": "credit"}),
    ("tender_variance", {"by_outlet": True}),
    ("cash_flow", {"scenario": "scheduled", "days": 7}),
    ("verify", {}),
    ("source", {"references": [{"worksheet": "Summary", "row": 3}]}),
])
def test_each_registered_langchain_tool_returns_valid_compact_source_results(registry, name, arguments):
    raw = registry.tools[name].invoke(arguments)
    result = ToolResult.model_validate(raw)
    assert result.status == "ok"
    assert result.record_count > 0
    assert result.evidence and result.evidence_count >= len(result.evidence)
    assert registry.validate_sources([result])
    for fact in raw["facts"]:
        if fact["unit"] != "count" and fact["value"] is not None:
            assert isinstance(fact["value"], str)
    invalid = registry.tools[name].invoke({**arguments, "unsupported_option": True})
    assert ToolResult.model_validate(invalid).status == "invalid"


@pytest.mark.parametrize(("name", "arguments", "status"), [
    ("sales", {"period": {"kind": "dates", "start": "2026-10-02", "end": "2026-10-01"}}, "invalid"),
    ("sales", {"period": {"kind": "month", "month": 8, "year": 2026}}, "unavailable"),
    ("outlets", {"outlets": ["Unknown restaurant"]}, "invalid"),
    ("aggregator", {"platforms": ["unknown"]}, "invalid"),
    ("payables", {"vendors": ["Unknown supplier"]}, "invalid"),
    ("payables", {"as_of": "2026-10-31"}, "invalid"),
    ("ageing", {"as_of": "2026-10-31"}, "invalid"),
    ("bank", {"category": "unknown category"}, "invalid"),
    ("cash_flow", {"scenario": "scheduled", "days": 0}, "invalid"),
    ("cash_flow", {"scenario": "manual", "events": [
        {"day": "2026-12-01", "direction": "outflow", "amount": 123.45},
    ]}, "invalid"),
    ("source", {"references": [{"worksheet": "Unknown", "row": 2}]}, "empty"),
])
def test_invalid_semantics_and_historical_requests(registry, name, arguments, status):
    assert registry.invoke(name, arguments).status == status


def test_snapshot_relative_date_rules():
    context = ReportingContext(start=date(2026, 9, 1), cutoff=date(2026, 11, 30))
    period, notes = Period(kind="last_month").resolve(context)
    assert (period.start, period.end) == (date(2026, 11, 1), date(2026, 11, 30))
    assert "2026-12-01" in notes[0]
    incomplete = ReportingContext(start=context.start, cutoff=date(2026, 11, 23))
    assert Period(kind="latest_complete_month").resolve(incomplete)[0].end == date(2026, 10, 31)


def test_filtered_results_do_not_turn_absent_groups_into_zero(registry):
    report = registry.invoke("sales", {"channels": ["catering"], "outlets": ["Koramangala"],
                                       "period": {"kind": "dates", "start": "2026-11-01", "end": "2026-11-01"}})
    assert report.status == "empty"
    assert all(fact.value is None for fact in report.facts)


def test_manual_decimal_amount_is_exact(registry):
    report = registry.invoke("cash_flow", {"scenario": "manual", "events": [
        {"day": "2026-12-01", "direction": "outflow", "amount": "0.0001"},
    ]})
    facts = {fact.label: fact.value for fact in report.facts}
    assert facts["Simulated closing balance"] == Decimal("19165031.9499")


def test_trace_discloses_only_citation_metadata_and_database_is_read_only(registry):
    before = sha256(DATABASE.read_bytes()).hexdigest()
    with open_finance(DATABASE) as data:
        with pytest.raises(duckdb.Error, match="read-only"):
            data.connection.execute("CREATE TABLE ledgerflow.agent_write_test (id INTEGER)")
    result = registry.invoke("source", {"references": [{"worksheet": "Bank statement", "row": 100}]})
    assert result.rows[0].label == "Bank statement row 100"
    assert "stored cells" in result.rows[0].detail
    assert not result.rows[0].facts
    assert sha256(DATABASE.read_bytes()).hexdigest() == before
