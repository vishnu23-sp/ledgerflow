"""Sales metrics from Daily sales, with reusable outlet and channel grouping."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal
from uuid import UUID

from ledgerflow.finance.common import (
    DateRange, Dimension, FinanceData, Report, SourceRef, comparable_months, complete_sum, evidence, growth,
    money_difference, month_period, ratio, select_labels,
)
from ledgerflow.ingestion.quality import identifier


Grain = Literal["total", "day", "week", "month"]
SALES_SOURCES = ("Daily sales", "Outlets")
SALES_ASSUMPTIONS = ("Revenue and average order value use POS net sales. Catering enters through its POS channel.",
                     "Calendar weeks begin Monday. Group periods show the portion requested.")
SALES_METHOD = "Sum POS gross, discounts, loyalty, net, GST, billed amounts and orders. Divide net sales by orders for average order value."


@dataclass(frozen=True)
class SalesQuery:
    period: DateRange | None = None
    outlets: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()

    @property
    def filters(self) -> tuple:
        return (("outlets", self.outlets), ("channels", self.channels))


@dataclass(frozen=True)
class Sale:
    day: date
    location_id: UUID | None
    source_outlet: str | None
    channel: str
    orders: int
    gross: Decimal
    discounts: Decimal | None
    loyalty: Decimal | None
    net: Decimal
    gst: Decimal | None
    billed: Decimal
    source: SourceRef
    cash: Decimal | None = None
    upi: Decimal | None = None


@dataclass(frozen=True)
class SalesTotals:
    gross_sales: Decimal | None
    discounts: Decimal | None
    loyalty_redemptions: Decimal | None
    net_sales: Decimal | None
    gst_collected: Decimal | None
    total_billed: Decimal | None
    orders: int | None
    average_order_value: Decimal | None


@dataclass(frozen=True)
class SalesGroup:
    period: DateRange | None
    outlet: Dimension | None
    channel: str | None
    metrics: SalesTotals
    record_count: int
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class SalesComparison:
    current: Report[SalesTotals]
    baseline: Report[SalesTotals]
    net_change: Decimal | None
    net_growth_percent: Decimal | None


def sales_coverage(data: FinanceData) -> DateRange | None:
    start, end = data.query("""
        SELECT min(sale_date), max(sale_date) FROM ledgerflow.fact_daily_sale
        WHERE workbook_id = ? AND sale_date <= ?
    """, [data.reporting_date])[0]
    return DateRange(start, end) if start is not None else None


def sales_rows(data: FinanceData, query: SalesQuery) -> list[Sale]:
    location_ids = data.resolve("outlet", query.outlets)
    channels = select_labels(query.channels, (row[0] for row in data.query("""
        SELECT DISTINCT channel FROM ledgerflow.fact_daily_sale WHERE workbook_id = ?
    """)), "sales channel") if query.channels else ()
    conditions, params = ["f.workbook_id = ?", "f.sale_date <= ?"], [data.reporting_date]
    if query.period:
        conditions.append("f.sale_date BETWEEN ? AND ?")
        params.extend((query.period.start, query.period.end))
    if location_ids:
        conditions.append("f.location_id IN (SELECT unnest(?::UUID[]))")
        params.append(list(location_ids))
    if channels:
        conditions.append("lower(trim(f.channel)) IN (SELECT unnest(?::VARCHAR[]))")
        params.append(list(channels))
    rows = data.query(f"""
        SELECT f.sale_date, f.location_id, coalesce(f.source_outlet_name, f.source_outlet_code), f.channel,
               f.orders, f.gross_sales, f.discounts, f.loyalty_redeemed, f.net_sales, f.gst, f.total_billed,
               r.sheet_name, r.excel_row, f.cash, f.upi
        FROM ledgerflow.fact_daily_sale f JOIN ledgerflow.raw_source_row r USING (workbook_id, source_row_id)
        WHERE {' AND '.join(conditions)} ORDER BY f.sale_date, r.excel_row
    """, params)
    sales = [Sale(*fields, SourceRef(sheet, row), cash, upi) for *fields, sheet, row, cash, upi in rows]
    verify_pos_grain((row.location_id, row.day, row.channel) for row in sales)
    return sales


def verify_pos_grain(keys: Iterable[tuple[UUID | None, date, str]]) -> None:
    """Reject duplicate mapped outlet/day/channel keys after label normalization."""
    seen = set()
    for location, day, channel in keys:
        if location is None:
            continue
        key = location, day, identifier(channel)
        if key in seen:
            raise ValueError("Duplicate POS rows for a mapped outlet, sales date and channel. Review source grain before aggregating.")
        seen.add(key)


def sales_totals(rows: list[Sale]) -> SalesTotals:
    orders = sum(row.orders for row in rows) if rows else None
    net = complete_sum(row.net for row in rows)
    return SalesTotals(complete_sum(row.gross for row in rows), complete_sum(row.discounts for row in rows),
                       complete_sum(row.loyalty for row in rows), net, complete_sum(row.gst for row in rows),
                       complete_sum(row.billed for row in rows), orders, ratio(net, orders))


def sales_warnings(rows: list[Sale], period: DateRange | None, coverage: DateRange | None) -> list[str]:
    warnings = []
    if period and (coverage is None or period.start < coverage.start or period.end > coverage.end):
        warnings.append("Part of the requested period falls outside the available POS reporting dates.")
    if any(row.location_id is None for row in rows):
        warnings.append("Some sales rows have no verified outlet mapping.")
    if any(None in (row.discounts, row.loyalty, row.gst) for row in rows):
        warnings.append("Some optional sales components are missing. Their aggregate is unavailable.")
    if not rows:
        warnings.append("There are no matching POS sales records.")
    return warnings


def summarize_sales(data: FinanceData, query: SalesQuery = SalesQuery()) -> Report[SalesTotals]:
    coverage = sales_coverage(data)
    rows = sales_rows(data, query)
    period = query.period or coverage
    return data.report("sales", sales_totals(rows), period, query.filters, len(rows), SALES_METHOD,
                       SALES_SOURCES, (row.source for row in rows), warnings=sales_warnings(rows, period, coverage),
                       assumptions=SALES_ASSUMPTIONS)


def _bucket(day: date, grain: Grain) -> DateRange:
    if grain == "day":
        return DateRange(day, day)
    if grain == "week":
        monday = day - timedelta(days=day.weekday())
        return DateRange(monday, date.fromordinal(min(monday.toordinal() + 6, date.max.toordinal())))
    if grain == "month":
        return month_period(day.year, day.month)
    raise ValueError("Use total, day, week, or month as the sales grain.")


def _group_period(day: date, period: DateRange, grain: Grain) -> DateRange:
    bounds = _bucket(day, grain)
    return DateRange(max(bounds.start, period.start), min(bounds.end, period.end))


def group_sales(data: FinanceData, query: SalesQuery = SalesQuery(), *, grain: Grain = "total",
                by_outlet: bool = False, by_channel: bool = False) -> Report[tuple[SalesGroup, ...]]:
    if grain not in ("total", "day", "week", "month"):
        raise ValueError("Use total, day, week, or month as the sales grain.")
    coverage = sales_coverage(data)
    period = query.period or coverage
    rows = sales_rows(data, query)
    outlets = data.dimensions("outlet") if by_outlet else {}
    groups = defaultdict(list)
    dimensions = set()
    for row in rows:
        outlet = (outlets.get(row.location_id) or Dimension(None, None, row.source_outlet or "Unmapped outlet", "unmapped")) if by_outlet else None
        channel = row.channel.strip().casefold() if by_channel else None
        dimensions.add((outlet, channel))
        group_period = period if grain == "total" else _group_period(row.day, period, grain)
        groups[group_period, outlet, channel].append(row)
    if period and grain != "total":
        # Pad only requested dimensions observed in this period. A blank bucket means no source rows.
        combinations = dimensions or ({(None, None)} if not by_outlet and not by_channel else set())
        day = period.start
        while day <= period.end and combinations:
            group_period = _group_period(day, period, grain)
            for outlet, channel in combinations:
                groups.setdefault((group_period, outlet, channel), [])
            if group_period.end == period.end:
                break
            day = group_period.end + timedelta(days=1)
    output = tuple(SalesGroup(window, outlet, channel, sales_totals(group), len(group), evidence(item.source for item in group))
                   for (window, outlet, channel), group in sorted(groups.items(), key=lambda item: (
                       item[0][0].start if item[0][0] else date.min, item[0][1].label if item[0][1] else "", item[0][2] or "")))
    warnings = sales_warnings(rows, period, coverage)
    if rows and any(not item.record_count for item in output):
        warnings.append("Some displayed groups have no matching source records.")
    return data.report("grouped_sales", output, period, query.filters, len(rows), SALES_METHOD, SALES_SOURCES,
                       (row.source for row in rows), warnings=warnings, assumptions=SALES_ASSUMPTIONS)


def compare_sales(data: FinanceData, current: SalesQuery, baseline: SalesQuery) -> SalesComparison:
    def filters(query: SalesQuery) -> tuple:
        return (frozenset(data.resolve("outlet", query.outlets)),
                frozenset(identifier(channel) for channel in query.channels))

    if filters(current) != filters(baseline):
        raise ValueError("Use the same outlet and channel filters for both comparison periods.")
    left, right = summarize_sales(data, current), summarize_sales(data, baseline)
    now, prior = left.value.net_sales, right.value.net_sales
    coverage = sales_coverage(data)
    comparable = periods_within_coverage(coverage, left.period, right.period)
    delta = money_difference(now, prior) if comparable and now is not None and prior is not None else None
    return SalesComparison(left, right, delta, growth(now, prior) if comparable else None)


def periods_within_coverage(coverage: DateRange | None, *periods: DateRange | None) -> bool:
    return coverage is not None and all(period is not None and coverage.contains(period.start)
                                        and coverage.contains(period.end) for period in periods)


def month_over_month(data: FinanceData, year: int, month: int, query: SalesQuery = SalesQuery()) -> SalesComparison:
    if query.period is not None:
        raise ValueError("Month-over-month reporting derives its own comparison periods.")
    coverage = sales_coverage(data)
    end = coverage.end if coverage else data.reporting_date
    current, previous = comparable_months(year, month, end)
    return compare_sales(data, replace(query, period=current), replace(query, period=previous))
