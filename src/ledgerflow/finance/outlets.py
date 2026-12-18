"""Comparable restaurant outlet performance using the POS sales engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from typing import Literal

from ledgerflow.finance.common import DateRange, Dimension, FinanceData, Report, comparable_months, growth, money_difference, money_sum, ratio
from ledgerflow.finance.sales import SalesGroup, SalesQuery, SalesTotals, group_sales, periods_within_coverage, sales_coverage


RankingMetric = Literal["net_sales", "gross_sales", "orders", "average_order_value"]
RANKING_METRICS = ("net_sales", "gross_sales", "orders", "average_order_value")


@dataclass(frozen=True)
class OutletPerformance:
    sales: SalesGroup
    contribution_percent: Decimal | None
    rank: int | None


@dataclass(frozen=True)
class OutletRanking:
    ranking_metric: RankingMetric
    rows: tuple[OutletPerformance, ...]
    best: tuple[Dimension, ...]
    worst: tuple[Dimension, ...]
    contribution_denominator: Decimal | None


@dataclass(frozen=True)
class OutletChange:
    outlet: Dimension
    current: SalesTotals | None
    baseline: SalesTotals | None
    net_change: Decimal | None
    growth_percent: Decimal | None


def _comparable(group: SalesGroup) -> bool:
    return group.outlet is not None and group.outlet.kind == "outlet"


def _rank(groups: tuple[SalesGroup, ...], metric: RankingMetric) -> dict[Dimension, int]:
    scores = []
    for group in groups:
        if not _comparable(group):
            continue
        totals = group.metrics
        if metric == "average_order_value":
            score = Fraction(totals.net_sales) / totals.orders if totals.orders and totals.net_sales is not None else None
        else:
            amount = getattr(totals, metric)
            score = Fraction(amount) if amount is not None else None
        if score is not None:
            scores.append((group.outlet, score))
    order = sorted(scores,
                   key=lambda item: (-item[1], item[0].label.casefold(), str(item[0].id)))
    ranks = {}
    prior, rank = None, 0
    for position, (outlet, score) in enumerate(order, 1):
        if prior != score:
            rank = position
        ranks[outlet] = rank
        prior = score
    return ranks


def rank_outlets(data: FinanceData, query: SalesQuery = SalesQuery(), *, metric: RankingMetric = "net_sales") -> Report[OutletRanking]:
    if metric not in RANKING_METRICS:
        raise ValueError(f"Unsupported outlet ranking metric: {metric!r}.")
    source = group_sales(data, query, by_outlet=True)
    scope = group_sales(data, replace(query, outlets=()), by_outlet=True) if query.outlets else source
    denominator = money_sum(item.metrics.net_sales for item in scope.value if _comparable(item))
    ranks = _rank(source.value, metric)
    rows = tuple(sorted((OutletPerformance(group, ratio(group.metrics.net_sales, denominator, percent=True)
                                           if _comparable(group) else None, ranks.get(group.outlet))
                         for group in source.value),
                        key=lambda item: (item.rank is None, item.rank or 0, item.sales.outlet.label.casefold(),
                                          str(item.sales.outlet.id))))
    best = tuple(item.sales.outlet for item in rows if item.rank == 1)
    worst_rank = max(ranks.values(), default=0)
    worst = tuple(item.sales.outlet for item in rows if item.rank == worst_rank)
    warnings = list(source.warnings)
    if any(not _comparable(group) for group in source.value):
        warnings.append("Non-restaurant locations and unmapped sales are shown without a restaurant rank or contribution percentage.")
    if any(group.outlet.kind == "unmapped" for group in scope.value):
        warnings.append("The contribution denominator uses mapped restaurant sales. Unmapped sales are visible in the unfiltered outlet report.")
    return data.report("outlet_performance", OutletRanking(metric, rows, best, worst, denominator if denominator > 0 else None),
                       source.period, source.filters, source.record_count, "Rank mapped restaurant outlets in descending metric order. "
                       "Revenue contribution divides outlet net sales by all comparable outlets' net sales in the same period and channels.",
                       source.data_sources, (*source.source_evidence, *scope.source_evidence), warnings=warnings, assumptions=(
                           "Equal scores share a rank and the next rank skips the tied positions.",
                           "This report measures revenue and order volume. Expense allocation would be needed for outlet profit.",
                       ))


def outlet_channels(data: FinanceData, query: SalesQuery = SalesQuery()) -> Report[tuple[SalesGroup, ...]]:
    return group_sales(data, query, by_outlet=True, by_channel=True)


def compare_outlets(data: FinanceData, current: DateRange, baseline: DateRange,
                    query: SalesQuery = SalesQuery()) -> Report[tuple[OutletChange, ...]]:
    left = group_sales(data, replace(query, period=current), by_outlet=True)
    right = group_sales(data, replace(query, period=baseline), by_outlet=True)
    current_sales = {item.outlet: item.metrics for item in left.value}
    prior_sales = {item.outlet: item.metrics for item in right.value}
    coverage = sales_coverage(data)
    comparable = periods_within_coverage(coverage, current, baseline)
    result = []
    for outlet in sorted(current_sales.keys() | prior_sales.keys(), key=lambda item: (item.label, str(item.id))):
        actual, prior = current_sales.get(outlet), prior_sales.get(outlet)
        delta = money_difference(actual.net_sales, prior.net_sales) if comparable and actual is not None and prior is not None else None
        result.append(OutletChange(outlet, actual, prior, delta,
                                   growth(actual.net_sales, prior.net_sales) if delta is not None and comparable else None))
    return data.report("outlet_sales_change", tuple(result), current, left.filters, left.record_count + right.record_count,
                       "Subtract baseline net sales from current net sales and divide by a positive baseline for growth.",
                       left.data_sources, (*left.source_evidence, *right.source_evidence), warnings=(*left.warnings, *right.warnings),
                       assumptions=(f"Baseline from {baseline.start} through {baseline.end}.",))


def outlet_month_over_month(data: FinanceData, year: int, month: int,
                            query: SalesQuery = SalesQuery()) -> Report[tuple[OutletChange, ...]]:
    if query.period is not None:
        raise ValueError("Month-over-month reporting derives its own comparison periods.")
    coverage = sales_coverage(data)
    current, baseline = comparable_months(year, month, coverage.end if coverage else data.reporting_date)
    return compare_outlets(data, current, baseline, query)
