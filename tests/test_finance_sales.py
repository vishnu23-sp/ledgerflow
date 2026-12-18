from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from openpyxl import load_workbook

from ledgerflow.finance.common import DateRange, SourceRef, comparable_months, growth, month_period, open_finance
from ledgerflow.finance.sales import Sale, SalesQuery, group_sales, month_over_month, sales_totals, summarize_sales


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data/processed/ledgerflow.duckdb"
WORKBOOK = ROOT / "data/raw/restaurant_financial_data.xlsx"


def dec(value):
    return Decimal(str(value))


@pytest.fixture(scope="module")
def source_sales():
    if not WORKBOOK.exists() or not DATABASE.exists():
        pytest.skip("Local workbook and remediated DuckDB snapshot are required.")
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        iterator = iter(book["Daily sales"].values)
        headers = next(iterator)
        return [dict(zip(headers, row)) for row in iterator if row and row[0] is not None]
    finally:
        book.close()


def test_empty_zero_and_exact_decimal_sales():
    day = date(2026, 10, 1)
    sales = [Sale(day, None, None, "test", 0, Decimal("0.1000"), None, Decimal(0), Decimal(0),
                  Decimal("0.1001"), Decimal("0.1001"), SourceRef("Sales", 2))]
    result = sales_totals(sales)
    assert (result.net_sales, result.gst_collected, result.average_order_value, result.discounts) == (
        Decimal(0), Decimal("0.1001"), None, None,
    )
    assert sales_totals([]).orders is None
    assert growth(Decimal(1), Decimal(0)) is None
    assert growth(Decimal(1), Decimal(-1)) is None
    assert growth(Decimal(0), Decimal(1)) == Decimal(-100)
    with pytest.raises(ValueError, match="precedes"):
        DateRange(day, date(2026, 9, 30))
    partial, previous = comparable_months(2026, 11, date(2026, 11, 15))
    assert (partial.end, previous.end) == (date(2026, 11, 15), date(2026, 10, 15))


def test_sales_controls_and_periods(source_sales):
    expected_months = defaultdict(Decimal)
    expected_channels = defaultdict(Decimal)
    expected_outlets = defaultdict(Decimal)
    for row in source_sales:
        amount = dec(row["Net sales"])
        expected_months[row["Date"].month] += amount
        expected_channels[row["Channel"].casefold()] += amount
        expected_outlets[row["Outlet code"]] += amount
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        controls = list(book["Summary"].values)
        assert [dec(item) for item in controls[12][1:4]] == [expected_months[month] for month in (9, 10, 11)]
        assert {row[0].casefold(): dec(row[4]) for row in controls[16:21]} == expected_channels
        assert {row[0].casefold(): dec(row[4]) for row in controls[4:12]} == {
            row["Outlet"].casefold(): expected_outlets[row["Outlet code"]] for row in source_sales
        }
    finally:
        book.close()
    with open_finance(DATABASE) as data:
        total = summarize_sales(data)
        assert total.value.net_sales == sum(expected_months.values())
        assert total.record_count == len(source_sales)
        assert {item.period.start.month: item.metrics.net_sales for item in group_sales(data, grain="month").value} == expected_months
        assert {item.channel: item.metrics.net_sales for item in group_sales(data, by_channel=True).value} == expected_channels
        assert {item.outlet.code: item.metrics.net_sales for item in group_sales(data, by_outlet=True).value} == expected_outlets
        comparison = month_over_month(data, 2026, 11)
        assert comparison.net_change == expected_months[11] - expected_months[10]


def test_real_sales_combined_filters_and_missing_dates(source_sales):
    scope = SalesQuery(month_period(2026, 10), ("Koramangala",), ("Zomato",))
    expected = sum(dec(row["Net sales"]) for row in source_sales if row["Date"].month == 10
                   and row["Outlet"].casefold() == "koramangala" and row["Channel"].casefold() == "zomato")
    with open_finance(DATABASE) as data:
        actual = summarize_sales(data, scope)
        assert actual.value.net_sales == expected
        assert actual.source_evidence and actual.source_evidence[0].worksheet == "Daily sales"
        weekly = group_sales(data, scope, grain="week")
        assert sum(item.metrics.net_sales for item in weekly.value) == expected
        assert weekly.value[0].period.start == date(2026, 10, 1)
        empty = group_sales(data, SalesQuery(DateRange(date(2026, 12, 1), date(2026, 12, 2))), grain="day")
        assert empty.verification == "no_records"
        assert len(empty.value) == 2 and all(row.metrics.net_sales is None for row in empty.value)
        with pytest.raises(ValueError, match="unknown"):
            summarize_sales(data, SalesQuery(outlets=("unknown test outlet",)))
