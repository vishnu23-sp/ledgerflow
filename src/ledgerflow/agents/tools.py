"""Typed LangChain tools delegating calculations to the financial engine."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from hashlib import sha256
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import duckdb
from langchain_core.tools import StructuredTool
from langsmith import tracing_context
from pydantic import Field, ValidationError, field_validator, model_validator

from ledgerflow.agents.contracts import (
    Citation, Contract, Fact, Label, Labels, Period, ReportingContext, ResultRow, ToolResult,
)
from ledgerflow.finance.ageing import age_invoice, analyze_ageing
from ledgerflow.finance.aggregators import AggregatorReconciliation, PayoutBasis, PayoutQuery, PayoutStatus, SaleDateBridge
from ledgerflow.finance.bank import BankQuery, analyze_bank
from ledgerflow.finance.cash_flow import CashEvent, CashPlan, plan_overdue_payments, plan_scheduled_obligations, simulate_cash_flow
from ledgerflow.finance.common import DateRange, Dimension, FinanceData, Report, SourceRef, evidence, money_difference, money_sum, open_finance
from ledgerflow.finance.outlets import RankingMetric, compare_outlets, rank_outlets
from ledgerflow.finance.payables import InvoiceStatus, PayablesQuery, PaymentEvidence, analyze_payables, payable_rows
from ledgerflow.finance.sales import Grain, SalesQuery, compare_sales, group_sales, sales_coverage, sales_rows, summarize_sales
from ledgerflow.finance.tender_variance import VarianceQuery, analyze_tender_variance
from ledgerflow.finance.traceability import missing_sources, trace_sources
from ledgerflow.finance.verification import verify_calculations
from ledgerflow.reports.intent import ReportMode


EVIDENCE_LIMIT = 4
_DOCUMENT_LIMIT = ContextVar("document_row_limit", default=None)
_DOCUMENT_AUDIT = ContextVar("document_audit", default=False)
_DOCUMENT_MODE = ContextVar[ReportMode | None]("document_mode", default=None)


@contextmanager
def document_projection(explicit_limit: bool, *, audit: bool = False, mode: ReportMode | None = None) -> Iterator[None]:
    """Retain full evidence and expand preview rows for this tool execution only."""
    marker = _DOCUMENT_LIMIT.set(explicit_limit)
    detail = _DOCUMENT_AUDIT.set(audit or mode == "audit")
    presentation = _DOCUMENT_MODE.set(mode or ("audit" if audit else "executive"))
    try:
        yield
    finally:
        _DOCUMENT_LIMIT.reset(marker)
        _DOCUMENT_AUDIT.reset(detail)
        _DOCUMENT_MODE.reset(presentation)


class HistoricalArgs(Contract):
    period: Period | None = None

    @field_validator("period", mode="before", json_schema_input_type=Period | Literal["all"] | None)
    @classmethod
    def all_data_period(cls, value):
        return None if value == "all" else value


class ListedArgs(HistoricalArgs):
    limit: int = Field(5, ge=1, le=50)
    offset: int = Field(0, ge=0, le=50_000)


SalesMetric = Literal["gross_sales", "discounts", "loyalty_redemptions", "net_sales", "gst_collected",
                      "total_billed", "orders", "average_order_value"]


class SalesArgs(ListedArgs):
    outlets: Labels = ()
    channels: Labels = ()
    baseline: Period | None = None
    metric: SalesMetric = "net_sales"
    metrics: Annotated[tuple[SalesMetric, ...], Field(max_length=8)] = ()
    group: Literal["total", "channel", "outlet", "outlet_channel", "day", "week", "month"] = "total"
    order: Literal["source", "highest", "lowest"] = "source"

    @model_validator(mode="after")
    def check_comparison(self) -> "SalesArgs":
        if self.baseline and (not self.period or self.group != "total"):
            raise ValueError("Sales comparison requires current and baseline periods and total metrics.")
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Select each sales metric once.")
        return self


class OutletArgs(ListedArgs):
    outlets: Labels = ()
    channels: Labels = ()
    baseline: Period | None = None
    metric: RankingMetric = "net_sales"
    order: Literal["highest", "lowest"] = "highest"
    leaders_only: bool = False
    rank: int | None = Field(None, ge=1, le=100)

    @model_validator(mode="before")
    @classmethod
    def normalize_outlet_group(cls, value):
        if isinstance(value, dict) and value.get("group") == "outlet":
            return {key: item for key, item in value.items() if key != "group"}
        return value

    @model_validator(mode="after")
    def check_comparison(self) -> "OutletArgs":
        if self.baseline and (not self.period or self.metric != "net_sales" or self.leaders_only or self.rank):
            raise ValueError("Outlet change compares net sales across two specified periods.")
        if self.rank and (self.order != "highest" or self.leaders_only):
            raise ValueError("A specific rank uses descending complete rankings.")
        return self


class PayoutArgs(ListedArgs):
    platforms: Annotated[tuple[Literal["zomato", "swiggy"], ...], Field(max_length=2)] = ()
    outlets: Labels = ()
    basis: PayoutBasis = "settlement_period"
    view: Literal["reconcile", "sales_date_bridge", "sales_and_paid", "by_outlet"] = "reconcile"
    status: PayoutStatus | Annotated[tuple[PayoutStatus, ...], Field(min_length=1, max_length=7)] | None = None

    @field_validator("platforms", mode="before")
    @classmethod
    def normalize_platforms(cls, value):
        if isinstance(value, (tuple, list)):
            return [item.strip().casefold() if isinstance(item, str) else item for item in value]
        return value

    @model_validator(mode="after")
    def check_view(self) -> "PayoutArgs":
        if self.status and self.view != "reconcile":
            raise ValueError("Select the reconciliation view to filter settlement status.")
        if self.view in {"sales_date_bridge", "sales_and_paid"} and not self.period:
            raise ValueError("A sales date bridge requires a reporting period.")
        return self


class PayableArgs(ListedArgs):
    vendors: Labels = ()
    outlets: Labels = ()
    vendor_categories: Labels = ()
    invoice_categories: Labels = ()
    as_of: date | None = None
    invoice_statuses: Annotated[tuple[InvoiceStatus, ...], Field(max_length=6)] = ()
    payment_statuses: Annotated[tuple[PaymentEvidence, ...], Field(max_length=10)] = ()


class VendorArgs(PayableArgs):
    view: Literal["summary", "outstanding_vendors", "invoices", "payment_evidence", "groups"] = "summary"
    group_by: Literal["vendor", "outlet", "vendor_category", "invoice_category"] = "vendor"

    @model_validator(mode="before")
    @classmethod
    def outstanding_vendor_page(cls, value):
        if isinstance(value, dict) and value.get("view") == "outstanding_vendors" and "limit" not in value:
            return {**value, "limit": 50}
        return value

    @model_validator(mode="after")
    def validate_group(self) -> "VendorArgs":
        if self.group_by != "vendor" and self.view != "groups":
            raise ValueError("Use the groups view for a payable category or outlet breakdown.")
        return self


class AgeingArgs(PayableArgs):
    view: Literal["summary", "overdue_invoices", "vendors", "upcoming", "buckets"] = "summary"
    more_than_days: int | None = Field(None, ge=0, le=3650)
    upcoming_days: int = Field(7, ge=0, le=365)

    @model_validator(mode="after")
    def check_threshold(self) -> "AgeingArgs":
        if self.more_than_days is not None and self.view != "overdue_invoices":
            raise ValueError("A days-overdue threshold requires the overdue invoices view.")
        return self


class BankArgs(HistoricalArgs):
    account: Label | None = None
    direction: Literal["credit", "debit"] | None = None
    category: Label | None = None


class VarianceArgs(HistoricalArgs):
    outlets: Labels = ()
    by_outlet: bool = False


class ScenarioEvent(Contract):
    day: date
    direction: Literal["inflow", "outflow"]
    amount: Decimal = Field(gt=0, max_digits=18, decimal_places=4)

    @field_validator("amount", mode="before")
    @classmethod
    def exact_amount(cls, value) -> Decimal | str | int:
        if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
            raise ValueError("Use a decimal string or whole number for a monetary assumption.")
        return value


class CashArgs(Contract):
    days: int | None = Field(None, ge=1, le=366)
    end: date | None = None
    account: Label | None = None
    scenario: Literal["scheduled", "scheduled_and_overdue", "pay_overdue_only", "manual", "pay_payables"]
    events: Annotated[tuple[ScenarioEvent, ...], Field(max_length=10)] = ()
    payables_scope: PayableArgs | None = None

    @model_validator(mode="after")
    def check_scenario(self) -> "CashArgs":
        if self.days is not None and self.end is not None:
            raise ValueError("Supply one forecast horizon.")
        if self.scenario == "pay_overdue_only" and (self.end is not None or self.days not in {None, 1}):
            raise ValueError("An immediate overdue payment-only scenario uses one day.")
        if (self.scenario == "manual") != bool(self.events):
            raise ValueError("Manual events are required for a manual scenario.")
        if len(set(self.events)) != len(self.events):
            raise ValueError("Repeated identical manual events require one explicit total.")
        if (self.scenario == "pay_payables") != (self.payables_scope is not None):
            raise ValueError("A selected-payables scenario requires a payable scope.")
        return self


class VerifyArgs(Contract):
    scope: Literal["workbook"] = "workbook"


class TraceArgs(Contract):
    references: Annotated[tuple[Citation, ...], Field(min_length=1, max_length=12)]


class UnavailablePeriod(ValueError):
    def __init__(self, period: DateRange, cutoff: date):
        super().__init__("The requested period is outside workbook coverage.")
        self.period = period
        self.cutoff = cutoff


def reporting_context(data: FinanceData) -> ReportingContext:
    coverage = sales_coverage(data)
    return ReportingContext(start=coverage.start if coverage else None, cutoff=data.reporting_date,
                            workbook_id=str(data.workbook_id))


def _period(selection: Period | None, data: FinanceData) -> tuple[DateRange | None, tuple[str, ...]]:
    if selection is None:
        return None, ()
    context = reporting_context(data)
    period, assumptions = selection.resolve(context)
    if period.start > context.cutoff or (context.start and period.end < context.start):
        raise UnavailablePeriod(period, context.cutoff)
    if period.end > context.cutoff or (context.start and period.start < context.start):
        assumptions += ("The requested period extends outside the workbook coverage. Only supported records contribute.",)
    return period, assumptions


def _refs(refs: Iterable[SourceRef], limit: int = EVIDENCE_LIMIT, *, cover_worksheets: bool = False) -> tuple[Citation, ...]:
    ordered = evidence(refs)
    if cover_worksheets:
        by_sheet = {}
        for ref in ordered:
            by_sheet.setdefault(ref.worksheet, ref)
        ordered = tuple(dict.fromkeys((*by_sheet.values(), *ordered)))
    return tuple(Citation(worksheet=ref.worksheet, row=ref.row) for ref in ordered[:limit])


def _money(label: str, value: Decimal | None) -> Fact:
    return Fact(label=label, value=value)


def _count(label: str, value: int | None) -> Fact:
    return Fact(label=label, value=value, unit="count")


def _percent(label: str, value: Decimal | None) -> Fact:
    return Fact(label=label, value=value, unit="percent")


def _page(rows: list[ResultRow], args: ListedArgs) -> tuple[tuple[ResultRow, ...], tuple[str, ...]]:
    if _DOCUMENT_LIMIT.get() is False and args.offset == 0:
        return tuple(rows), ()
    selected = tuple(rows[args.offset:args.offset + args.limit])
    if len(selected) == len(rows):
        return selected, ()
    return selected, (f"Showing {len(selected)} of {len(rows)} rows at offset {args.offset}. Totals use the full selected cohort.",)


def _result(report: Report, title: str, facts: Iterable[Fact], *, rows: Iterable[ResultRow] = (),
            assumptions: tuple[str, ...] = (), warnings: tuple[str, ...] = (),
            extra_evidence: Iterable[SourceRef] = (), cover_worksheets: bool = False,
            baseline: DateRange | None = None) -> ToolResult:
    refs = evidence((*report.source_evidence, *extra_evidence))
    return ToolResult(status="empty" if report.verification == "no_records" else "ok",
                      title=title, currency=report.currency, workbook_id=str(report.workbook_id),
                      cutoff=report.reporting_date, start=report.period.start if report.period else None,
                      end=report.period.end if report.period else None, filters=report.filters,
                      baseline_start=baseline.start if baseline else None, baseline_end=baseline.end if baseline else None,
                      record_count=report.record_count, facts=tuple(facts), rows=tuple(rows),
                      evidence=_refs(refs, len(refs) if _DOCUMENT_LIMIT.get() is not None else EVIDENCE_LIMIT,
                                     cover_worksheets=cover_worksheets),
                      evidence_count=len(refs), data_sources=report.data_sources,
                      methodology=report.methodology,
                      warnings=tuple(dict.fromkeys((*report.warnings, *warnings))),
                      assumptions=tuple(dict.fromkeys((*report.assumptions, *assumptions))),
                      verification=report.verification)


def _sales_fact(totals, metric: str) -> Fact:
    value = getattr(totals, metric)
    label = metric.replace("_", " ").capitalize()
    return _count(label, value) if metric == "orders" else _money(label, value)


def _sales_records(data: FinanceData, query: SalesQuery, metrics: tuple[str, ...]) -> tuple[ResultRow, ...]:
    fields = {"gross_sales": "gross", "discounts": "discounts", "loyalty_redemptions": "loyalty", "net_sales": "net",
              "gst_collected": "gst", "total_billed": "billed", "orders": "orders"}
    selected = tuple(metric for metric in metrics if metric in fields) or ("net_sales", "orders")
    return tuple(ResultRow(label=f"{row.day} · {row.source_outlet or 'Unmapped outlet'} · {row.channel}",
                           facts=tuple(Fact(label=metric.replace("_", " ").capitalize(), value=getattr(row, fields[metric]),
                                            unit="count" if metric == "orders" else "money") for metric in selected),
                           evidence=_refs((row.source,)), document_role="transaction")
                 for row in sales_rows(data, query)) if _DOCUMENT_AUDIT.get() else ()


def _sales_detail(data: FinanceData, query: SalesQuery, args: SalesArgs,
                  metrics: tuple[str, ...], *, cohort: str = "") -> tuple[ResultRow, ...]:
    if _DOCUMENT_MODE.get() != "detailed" or _DOCUMENT_LIMIT.get():
        return ()
    rows = []
    for grain, role in (("day", "Daily sales"), ("channel", "Sales by channel")):
        if args.group == grain:
            continue
        grouped = group_sales(data, query, grain="day" if grain == "day" else "total", by_channel=grain == "channel")
        for group in grouped.value:
            label = group.period.start.isoformat() if grain == "day" else group.channel
            rows.append(ResultRow(label=label, document_role=f"{cohort}{role}",
                                  facts=tuple(_sales_fact(group.metrics, metric) for metric in metrics),
                                  evidence=_refs(group.evidence)))
    return tuple(rows)


def _sales(data: FinanceData, args: SalesArgs) -> ToolResult:
    period, notes = _period(args.period, data)
    query = SalesQuery(period, args.outlets, args.channels)
    metrics = args.metrics or (args.metric,)
    if _DOCUMENT_MODE.get() == "detailed":
        metrics = tuple(dict.fromkeys((*metrics, "orders", "average_order_value")))
    if args.baseline:
        baseline, baseline_notes = _period(args.baseline, data)
        comparison = compare_sales(data, query, SalesQuery(baseline, args.outlets, args.channels))
        current, prior = comparison.current, comparison.baseline
        measures = []
        for metric in metrics:
            for prefix, report in (("Current", current), ("Baseline", prior)):
                fact = _sales_fact(report.value, metric)
                measures.append(Fact(label=f"{prefix} {fact.label.lower()}", value=fact.value, unit=fact.unit))
        if "net_sales" in metrics:
            measures.extend((_money("Net sales change", comparison.net_change),
                             _percent("Growth", comparison.net_growth_percent)))
        return _result(current, "Sales period comparison", measures,
                       baseline=baseline,
                       assumptions=(*notes, *baseline_notes, f"Baseline {baseline.start} to {baseline.end}."),
                       warnings=prior.warnings, extra_evidence=prior.source_evidence,
                       rows=(ResultRow(label="Baseline", evidence=_refs(prior.source_evidence)),
                             *_sales_detail(data, query, args, metrics, cohort="Current period · "),
                             *_sales_detail(data, SalesQuery(baseline, args.outlets, args.channels), args, metrics,
                                            cohort="Baseline period · "),
                             *_sales_records(data, query, metrics),
                             *_sales_records(data, SalesQuery(baseline, args.outlets, args.channels), metrics)))
    if args.group == "total":
        report = summarize_sales(data, query)
        return _result(report, "Sales" if args.channels else "Sales across all channels",
                       (_sales_fact(report.value, metric) for metric in metrics), assumptions=notes,
                       rows=(*_sales_detail(data, query, args, metrics), *_sales_records(data, query, metrics)))
    grain: Grain = args.group if args.group in {"day", "week", "month"} else "total"
    report = group_sales(data, query, grain=grain, by_outlet=args.group in {"outlet", "outlet_channel"},
                         by_channel=args.group in {"channel", "outlet_channel"})
    groups = list(report.value)
    if args.order != "source":
        sort_metric = args.metric if args.metric in metrics else metrics[0]
        present = [row for row in groups if getattr(row.metrics, sort_metric) is not None]
        present.sort(key=lambda row: getattr(row.metrics, sort_metric), reverse=args.order == "highest")
        groups = present + [row for row in groups if getattr(row.metrics, sort_metric) is None]
        notes += (f"Groups are ordered by {sort_metric.replace('_', ' ')}.",)
    rows = [ResultRow(label=" / ".join(
        part for part in (row.outlet.label if row.outlet else None, row.channel,
                          f"{row.period.start} to {row.period.end}" if grain != "total" and row.period else None)
        if part), facts=tuple(_sales_fact(row.metrics, metric) for metric in metrics), evidence=_refs(row.evidence, 1))
        for row in groups]
    page, page_notes = _page(rows, args)
    supporting = ()
    if _DOCUMENT_MODE.get() == "detailed":
        totals = summarize_sales(data, query).value
        supporting = tuple(_sales_fact(totals, metric) for metric in metrics)
    return _result(report, "Sales by " + args.group.replace("_", " "), supporting, rows=(
                   *page, *_sales_detail(data, query, args, metrics), *_sales_records(data, query, metrics)),
                   assumptions=(*notes, *page_notes))


def _outlets(data: FinanceData, args: OutletArgs) -> ToolResult:
    period, notes = _period(args.period, data)
    query = SalesQuery(period, args.outlets, args.channels)
    if args.baseline:
        baseline, baseline_notes = _period(args.baseline, data)
        report = compare_outlets(data, period, baseline, query)
        present = [row for row in report.value if row.net_change is not None]
        present.sort(key=lambda row: row.net_change, reverse=args.order == "highest")
        rows = [
            ResultRow(label=row.outlet.label, facts=(
                _money("Current net sales", row.current.net_sales if row.current else None),
                _money("Baseline net sales", row.baseline.net_sales if row.baseline else None),
                _money("Change", row.net_change), _percent("Growth", row.growth_percent),
            )) for row in (*present, *(row for row in report.value if row.net_change is None))
        ]
        page, page_notes = _page(rows, args)
        return _result(report, "Outlet sales comparison", (), rows=(*page, *_sales_records(data, query, ("net_sales",)),
                       *_sales_records(data, SalesQuery(baseline, args.outlets, args.channels), ("net_sales",))),
                       assumptions=(*notes, *baseline_notes, *page_notes), baseline=baseline)
    report = rank_outlets(data, query, metric=args.metric)
    ranked = report.value.rows
    comparable = [row for row in ranked if row.rank is not None]
    comparable.sort(key=lambda row: row.rank, reverse=args.order == "lowest")
    if args.rank:
        comparable = [row for row in comparable if row.rank == args.rank]
        if not comparable:
            notes += (f"No outlet holds rank {args.rank} under the competition ranking rules.",)
    elif args.leaders_only and comparable:
        rank = comparable[0].rank
        comparable = [row for row in comparable if row.rank == rank]
    other = [row for row in ranked if row.rank is None and args.rank is None]
    rows = [ResultRow(label=row.sales.outlet.label,
                      facts=(_sales_fact(row.sales.metrics, args.metric),
                             _percent("Net sales contribution", row.contribution_percent)),
                      evidence=_refs(row.sales.evidence, 1),
                      detail=f"Rank {row.rank}" if row.rank is not None else "Outside comparable restaurant rankings")
            for row in [*comparable, *other]]
    page, page_notes = _page(rows, args)
    heading = "Highest-performing outlets" if args.order == "highest" else "Lowest-performing outlets"
    return _result(report, heading if args.leaders_only else "Outlet performance", (),
                   rows=(*page, *(_sales_records(data, query, (args.metric,)) if not args.leaders_only and not args.rank else ())),
                   assumptions=(*notes, *page_notes))


def _payout_facts(value) -> tuple[Fact, ...]:
    return (
        _money("Bank-verified credits", value.total_verified_credit),
        _money("Bank-verified credits posted in period", value.verified_credit_in_period),
        _money("Expected payout", value.expected_payout), _money("Recorded settlement receipts", value.recorded_receipts),
        _money("Settlement net sales", value.components.net_sales),
        _money("Commission", value.components.commission), _money("GST on commission", value.components.commission_gst),
        _money("Penalties", value.components.penalties), _money("Advertising", value.components.advertising),
        _money("TDS withheld", value.components.tds), _money("Pending expected payout", value.pending_expected),
        _money("Expected amount with missing bank credit", value.missing_unpaid_expected),
        _money("Confirmed shortfall", value.confirmed_shortfall), _money("Confirmed excess", value.confirmed_excess),
        *(_count(status.value.replace("_", " ").capitalize() + " settlements", count)
          for status, count in value.statuses.items() if count),
    )


def _bridge_facts(value: SaleDateBridge) -> tuple[Fact, ...]:
    return (
        _money("POS net sales", value.pos_sales),
        _money("POS net sales with supported settlement evidence", value.pos_sales_in_period_verified),
        _money("POS net sales without supported settlement evidence", value.pos_sales_without_supported_settlement),
        _money("Expected payout attributable to sales dates", value.expected_for_sales_period),
        _count("Cross-month settlements", value.cross_boundary_settlements),
        _money("Advertising without supported daily allocation", value.unallocated_advertising),
        _money("TDS without supported daily allocation", value.unallocated_tds),
    )


def _payouts(data: FinanceData, args: PayoutArgs) -> ToolResult:
    period, notes = _period(args.period, data)
    engine = AggregatorReconciliation(data)
    basis = "payout_date" if args.view == "sales_and_paid" else args.basis
    query = PayoutQuery(period, args.platforms, args.outlets, basis)
    selected_statuses = ((args.status,) if isinstance(args.status, PayoutStatus) else args.status or ())
    if args.view == "sales_date_bridge":
        bridge = engine.sales_period_bridge(query)
        rows = ()
        if _DOCUMENT_MODE.get() in {"detailed", "audit"}:
            rows = tuple(ResultRow(label=f"{part.outlet.label} · {part.platform}",
                                   detail=f"{part.period.start} to {part.period.end}",
                                   facts=(_money("POS net sales", part.components.net_sales if part.components else None),
                                          _money("Expected payout", part.components.expected if part.components else None)),
                                   evidence=_refs(part.evidence), document_role="settlement")
                         for part in bridge.value.slices)
        return _result(bridge, "Aggregator reconciliation by POS sales date", _bridge_facts(bridge.value),
                       rows=rows, assumptions=notes)
    report = engine.reconcile(query)
    title = f"Aggregator payouts by {basis.replace('_', ' ')}"
    if args.view == "by_outlet":
        groups = engine.grouped(query, by_outlet=True)
        rows = [ResultRow(label=" / ".join(labels[0] for _, labels in part.filters[-2:] if len(labels) == 1),
                          facts=_payout_facts(part.value), evidence=_refs(part.source_evidence, 1))
                for part in groups]
    if args.view != "by_outlet" or _DOCUMENT_AUDIT.get():
        needs_review = {PayoutStatus.MISSING_CREDIT, PayoutStatus.SHORT, PayoutStatus.EXCESS,
                        PayoutStatus.UNRESOLVED, PayoutStatus.PENDING}
        settlements = sorted(report.value.rows, key=lambda row: row.status not in needs_review)
        settlements_rows = [ResultRow(label=f"{row.settlement.platform.capitalize()} {row.settlement.outlet.label}",
                          detail=f"{row.status.value.replace('_', ' ')} · {row.settlement.period.start} to {row.settlement.period.end}",
                          facts=(_money("Expected payout", row.settlement.reported_expected),
                                 _money("Verified bank credit", row.verified_credit)),
                          evidence=_refs((row.settlement.source, *row.evidence), 2))
                for row in settlements if not selected_statuses or row.status in selected_statuses]
        if _DOCUMENT_LIMIT.get() is not None:
            selected = (row for row in settlements if not selected_statuses or row.status in selected_statuses)
            settlements_rows = [item.model_copy(update={
                "attributes": (("Period", f"{row.settlement.period.start:%d %b}–{row.settlement.period.end:%d %b %y}"),
                               ("Status", row.status.value.replace("_", " "))),
                "document_role": "exception" if row.status in needs_review else "transaction",
                "facts": (*item.facts[:2], _money("Receipt Δ", row.confirmed_difference)),
            }) for item, row in zip(settlements_rows, selected, strict=True)]
        rows = (*rows, *settlements_rows) if args.view == "by_outlet" else settlements_rows
    page, page_notes = _page(rows, args)
    assumptions = (*notes, *page_notes)
    if selected_statuses:
        assumptions += ("Only the settlement list is filtered by status. Totals cover the full selected cohort.",)
    facts = _payout_facts(report.value)
    warnings = ()
    refs: tuple[SourceRef, ...] = ()
    if args.view == "sales_and_paid":
        bridge = engine.sales_period_bridge(query)
        value = report.value
        gap = money_difference(value.expected_payout, value.total_verified_credit) if (
            value.expected_payout is not None and value.total_verified_credit is not None
        ) else None
        facts = (*facts[:1], _money("Expected minus matched credits for payout-date settlements", gap),
                 *facts[1:], *_bridge_facts(bridge.value))
        warnings = bridge.warnings
        refs = bridge.source_evidence
        if refs:
            page = (ResultRow(label="POS sales-date evidence", evidence=_refs(refs)), *page)
        assumptions += (*bridge.assumptions,
                        "Sales can settle in a later month. Payout-date settlements and POS sales in the same "
                        "calendar period cover different activity. "
                        "The difference between POS sales and bank credits does not measure a payout loss.")
    elif _DOCUMENT_LIMIT.get() is not None:
        value = report.value
        gap = money_difference(value.expected_payout, value.total_verified_credit) if (
            value.expected_payout is not None and value.total_verified_credit is not None
        ) else None
        facts = (*facts, _money("Reconciliation gap", gap))
    return _result(report, title, facts, rows=page, assumptions=assumptions,
                   warnings=warnings, extra_evidence=refs)


def _payable_query(data: FinanceData, args: PayableArgs) -> tuple[PayablesQuery, tuple[str, ...]]:
    period, notes = _period(args.period, data)
    return PayablesQuery(invoice_period=period, vendors=args.vendors, outlets=args.outlets,
                         vendor_categories=args.vendor_categories, invoice_categories=args.invoice_categories,
                         reporting_date=args.as_of if not isinstance(args, AgeingArgs) else None,
                         invoice_statuses=args.invoice_statuses, payment_statuses=args.payment_statuses), notes


def _vendors(data: FinanceData, args: VendorArgs) -> ToolResult:
    query, notes = _payable_query(data, args)
    report = analyze_payables(data, query, group_by=args.group_by)
    totals = report.value.totals
    facts = (
        _money("Outstanding vendor balances", totals.outstanding),
        _count("Vendors with outstanding balances", totals.vendors_with_outstanding),
        _count("Open invoices", totals.open_invoices), _money("Invoice total", totals.invoice_total),
        _money("Recorded cumulative payments", totals.recorded_paid),
        _money("Bank-verified allocated payments", totals.bank_verified_paid),
        *(_count(status.value.replace("_", " ").capitalize() + " invoices", count)
          for status, count in totals.payment_evidence.items() if count),
    )
    rows = []
    if args.view == "outstanding_vendors" or (args.view == "summary" and _DOCUMENT_LIMIT.get() is not None):
        rows = [ResultRow(label=group.key.label, facts=(_money("Outstanding", group.totals.outstanding),
                                                       _count("Open invoices", group.totals.open_invoices)),
                          evidence=(_refs((ref for ref in group.evidence if ref.worksheet == "Purchase invoices"), 1)
                                    + _refs((ref for ref in group.evidence if ref.worksheet == "Bank statement"), 1)
                                    if _DOCUMENT_LIMIT.get() is not None else _refs(group.evidence, 1)))
                for group in report.value.groups if group.totals.vendors_with_outstanding]
    elif args.view == "groups":
        rows = [ResultRow(label=group.key.label if isinstance(group.key, Dimension) else group.key,
                          facts=(_money("Outstanding", group.totals.outstanding),
                                 _money("Invoice total", group.totals.invoice_total),
                                 _count("Open invoices", group.totals.open_invoices)),
                          evidence=_refs(group.evidence, 1)) for group in report.value.groups]
        notes += (f"Groups use {args.group_by.replace('_', ' ')}.",)
    elif args.view in {"invoices", "payment_evidence"}:
        rows = [ResultRow(label=f"{row.source.worksheet} row {row.source.row}",
                          facts=(_money("Outstanding", row.outstanding), _money("Recorded paid", row.recorded_paid),
                                 _money("Bank-verified paid", row.verified_paid)),
                          detail=row.payment_evidence.value.replace("_", " "), evidence=_refs(row.evidence, 2))
                for row in report.value.invoices]
    page, page_notes = _page(rows, args)
    if _DOCUMENT_AUDIT.get() and args.view not in {"invoices", "payment_evidence"}:
        page = (*page, *(ResultRow(label=row.vendor.label, detail=row.invoice_number,
                                  facts=(_money("Outstanding", row.outstanding), _money("Recorded paid", row.recorded_paid),
                                         _money("Bank-verified paid", row.verified_paid)),
                                  evidence=_refs((row.source,)), document_role="transaction")
                         for row in report.value.invoices
                         if args.view != "outstanding_vendors" or row.outstanding is not None and row.outstanding > 0))
    return _result(report, "Vendor payables", facts, rows=page, assumptions=(*notes, *page_notes))


def _ageing(data: FinanceData, args: AgeingArgs) -> ToolResult:
    query, notes = _payable_query(data, args)
    report = analyze_ageing(data, query, age_on=args.as_of, upcoming_days=args.upcoming_days)
    value = report.value
    facts = (_money("Overdue outstanding", value.overdue), _count("Overdue invoices", value.overdue_invoice_count),
             _money("Outstanding", value.outstanding), _money("Not yet due", value.not_yet_due),
             _money("Unclassified outstanding", value.unclassified))
    rows = []
    if args.view == "buckets" or (args.view == "summary" and _DOCUMENT_LIMIT.get() is not None):
        rows = [ResultRow(label=bucket.bucket.value, facts=(_money("Outstanding", bucket.amount),
                                                           _count("Invoice count", bucket.invoice_count)))
                for bucket in value.bucket_totals]
        if _DOCUMENT_MODE.get() == "detailed":
            rows.extend(ResultRow(label=vendor.vendor.label, facts=(_money("Overdue", vendor.overdue),
                                  _count("Overdue invoices", vendor.overdue_count)),
                                  evidence=_refs(vendor.evidence, 2), document_role="vendor")
                        for vendor in value.vendor_priorities)
    elif args.view == "vendors":
        rows = [ResultRow(label=vendor.vendor.label, facts=(_money("Overdue", vendor.overdue),
                                                           _count("Overdue invoices", vendor.overdue_count)),
                          evidence=_refs(vendor.evidence, 1)) for vendor in value.vendor_priorities]
    elif args.view in {"overdue_invoices", "upcoming"}:
        invoices = value.oldest_overdue if args.view == "overdue_invoices" else value.upcoming
        eligible = [item for item in invoices if args.more_than_days is None
                    or (item.days_overdue is not None and item.days_overdue > args.more_than_days)]
        rows = [ResultRow(label=f"{item.invoice.source.worksheet} row {item.invoice.source.row}",
                          detail=f"Due {item.invoice.due_date}", evidence=_refs(item.invoice.evidence, 2),
                          facts=(_money("Outstanding", item.invoice.outstanding),
                                 _count("Days overdue", item.days_overdue))) for item in eligible]
        if args.view == "upcoming":
            facts = (_money("Upcoming amount", value.upcoming_amount), *facts)
        if args.more_than_days is not None:
            facts = (_count("Invoices meeting age threshold", len(eligible)),
                     _money("Amount meeting age threshold",
                            money_sum(item.invoice.outstanding for item in eligible) if report.record_count else None),
                     *facts)
            notes += (f"The invoice list filters for more than {args.more_than_days} days overdue. "
                      "Overall ageing totals use all filtered invoices.",)
    page, page_notes = _page(rows, args)
    if _DOCUMENT_AUDIT.get() and args.view not in {"overdue_invoices", "upcoming"}:
        page = (*page, *(ResultRow(label=aged.invoice.vendor.label, detail=aged.bucket.value,
                                  facts=(_money("Outstanding", aged.invoice.outstanding), _count("Days overdue", aged.days_overdue)),
                                  evidence=_refs((aged.invoice.source,)), document_role="transaction")
                         for invoice in payable_rows(data, query) if (aged := age_invoice(invoice, value.age_on)) is not None))
    return _result(report, "Invoice ageing", facts, rows=page,
                   assumptions=(f"Ageing date {value.age_on}.", *notes, *page_notes))


def _bank(data: FinanceData, args: BankArgs) -> ToolResult:
    period, notes = _period(args.period, data)
    report = analyze_bank(data, BankQuery(period, args.account, args.direction, args.category))
    value = report.value
    balances = [account for account in value.accounts if account.coverage] or list(value.accounts)
    rows = [ResultRow(label=f"Bank account {index}",
                      facts=(_money("Opening balance", account.opening), _money("Closing balance", account.closing)),
                      detail="Statement roll-forward verified" if account.verified else "Closing balance verification incomplete",
                      evidence=_refs(account.evidence, 2))
            for index, account in enumerate(balances if _DOCUMENT_LIMIT.get() is not None else balances[:10], 1)]
    if len(balances) > len(rows):
        notes += ("Select one account to see additional account balances.",)
    document_facts = ()
    if _DOCUMENT_LIMIT.get() is not None:
        by_month = defaultdict(list)
        for day, flow in value.by_posting_date:
            by_month[day.replace(day=1)].append(flow)
        rows.extend(ResultRow(label=f"{month:%B %Y}", document_role="month",
                              facts=(_money("Credits", money_sum(flow.credits for flow in flows)),
                                     _money("Debits", money_sum(flow.debits for flow in flows))))
                    for month, flows in sorted(by_month.items()))
        rows.extend(ResultRow(label=category, document_role="category", facts=(
            _money("Credits", flow.credits), _money("Debits", flow.debits), _count("Movements", flow.count),
        )) for category, flow in value.by_category)
        unclassified = [row for row in value.movements if row.category.startswith("Unclassified")]
        document_facts = (_count("Covered accounts", sum(account.coverage is not None for account in value.accounts)),
                          _count("Unclassified movements", len(unclassified)),
                          _money("Unclassified credits", money_sum(row.deposit for row in unclassified if row.deposit is not None)),
                          _money("Unclassified debits", money_sum(row.withdrawal for row in unclassified if row.withdrawal is not None)))

        def movement_row(row, role: str) -> ResultRow:
            return ResultRow(label=f"{row.posting_date} · {row.category}", evidence=_refs((row.source,)),
                             facts=(_money("Posted credit", row.deposit), _money("Posted debit", row.withdrawal)),
                             document_role=role, not_applicable=("Posted debit",) if row.deposit is not None and
                             row.withdrawal is None else ("Posted credit",) if row.withdrawal is not None and
                             row.deposit is None else ())

        if unclassified:
            largest = max(unclassified, key=lambda row: abs(row.net))
            rows.append(movement_row(largest, "highlight"))
        rows.extend(movement_row(row, "transaction") for row in value.movements)
    return _result(report, "Bank transactions and balances", (
        _money("Posted credits", value.flow.credits), _money("Posted debits", value.flow.debits),
        _money("Net posted movement", value.flow.net), _count("Posted movements", value.flow.count), *document_facts,
    ), rows=rows, assumptions=notes).model_copy(update={
        "filters": tuple((name, labels) for name, labels in report.filters if name != "account"),
        "account_scope": _account_scope(next(iter(dict(report.filters).get("account", ())), None)),
    })


def _account_scope(account: str | None) -> str | None:
    return sha256(account.strip().casefold().encode()).hexdigest() if account else None


def _variance(data: FinanceData, args: VarianceArgs) -> ToolResult:
    period, notes = _period(args.period, data)
    report = analyze_tender_variance(data, VarianceQuery(period, args.outlets))
    value = report.value
    rows = [ResultRow(label=outlet.label, facts=(_money("Net variance", totals.net_difference),
                                               _count("Tender offsets", totals.offsets)))
            for outlet, totals in (value.by_outlet if _DOCUMENT_LIMIT.get() is not None else value.by_outlet[:10])
            ] if args.by_outlet or _DOCUMENT_MODE.get() == "detailed" else []
    if _DOCUMENT_AUDIT.get():
        rows.extend(ResultRow(label=f"{row.day} · {row.outlet.label}", detail=row.classification,
                              facts=(_money("Cash difference", row.cash_difference), _money("UPI difference", row.upi_difference),
                                     _money("Net variance", row.net_difference)), evidence=_refs((row.source,)),
                              document_role="transaction") for row in value.observations)
    if args.by_outlet and len(value.by_outlet) > len(rows):
        notes += ("The report lists the first ten outlets. Filter by outlet for other rows.",)
    return _result(report, "Cash and UPI variance", (
        _money("Net variance", value.totals.net_difference), _money("Cash difference", value.totals.cash_difference),
        _money("UPI difference", value.totals.upi_difference), _count("Tender offsets", value.totals.offsets),
        _count("Incomplete observations", value.totals.incomplete),
    ), rows=rows, assumptions=notes)


def _cash(data: FinanceData, args: CashArgs) -> ToolResult:
    start = data.reporting_date + timedelta(days=1)
    default_days = 1 if args.scenario == "pay_overdue_only" else 7
    end = args.end or start + timedelta(days=(args.days or default_days) - 1)
    if not 0 <= (end - start).days < 366:
        raise ValueError("The scenario horizon must be within 366 days after the cutoff.")
    period = DateRange(start, end)
    notes = () if args.end or args.days or default_days == 1 else ("The scenario assumes a seven-day horizon.",)
    if args.scenario == "manual":
        plan = CashPlan(events=tuple(CashEvent(str(index), item.day, item.direction, item.amount, "User assumption")
                                     for index, item in enumerate(args.events)))
    elif args.scenario == "pay_payables":
        assert args.payables_scope is not None
        query, scope_notes = _payable_query(data, args.payables_scope)
        payable = analyze_payables(data, query)
        if not payable.value.invoices or any(row.outstanding is None for row in payable.value.invoices):
            raise ValueError("A vendor payment scenario requires known balances in the selected scope.")
        events = tuple(CashEvent(str(row.id), start, "outflow", row.outstanding, "Pay selected invoice",
                                 "open vendor invoice", row.evidence)
                       for row in payable.value.invoices if row.outstanding > 0)
        plan = CashPlan(events, payable.warnings, (*scope_notes, *payable.assumptions,
                        "Pay every positive invoice balance in the selected payable scope on day one.",
                        "The scenario excludes unrelated receipts and scheduled payments."))
    elif args.scenario == "pay_overdue_only":
        plan = plan_overdue_payments(data, period)
    else:
        plan = plan_scheduled_obligations(data, period, pay_overdue_on_start=args.scenario == "scheduled_and_overdue")
    report = simulate_cash_flow(data, period, plan, account=args.account)
    value = report.value
    rows = () if _DOCUMENT_LIMIT.get() is None else tuple(
        ResultRow(label=str(day.day), facts=(_money("Daily closing balance", day.closing_balance),
                                            _money("Scheduled receipts", day.deposits),
                                            _money("Scheduled payments", day.withdrawals)),
                  evidence=_refs((ref for event in day.events for ref in event.evidence), len(report.source_evidence)),
                  document_role="day") for day in value.days
    )
    if _DOCUMENT_AUDIT.get():
        rows = (*rows, *(ResultRow(label=f"{event.day} · {event.direction}", detail=event.description,
                                  facts=(_money("Amount", event.amount),), evidence=_refs(event.evidence),
                                  document_role="transaction") for event in plan.events))
    return _result(report, "Simulated cash flow", (
        _money("Verified opening balance", value.opening_balance), _money("Simulated inflows", value.inflows),
        _money("Simulated outflows", value.outflows), _money("Simulated closing balance", value.closing_balance),
        _money("Minimum simulated daily balance", value.minimum_daily_balance),
        *((_money("Net cash movement", value.net_movement),) if _DOCUMENT_LIMIT.get() is not None else ()),
    ), rows=rows, assumptions=notes, cover_worksheets=True)


def _verify(data: FinanceData, workbook: Path, database: Path) -> ToolResult:
    result = verify_calculations(workbook, database)
    if result.workbook_id != data.workbook_id:
        raise ValueError("The verification report covers a different workbook.")
    refs = evidence(ref for check in result.checks for ref in check.evidence)
    report = data.report("calculation_verification", result, None, (), len(result.checks),
                         "Recompute the selected financial controls independently from the original workbook.",
                         (), refs, warnings=() if result.verified else ("Independent verification found differences.",),
                         verification="independently_verified" if result.verified else "verification_failed")
    return _result(report, "Independent financial verification", (
        _count("Checks run", len(result.checks)),
        _count("Checks matched", sum(check.status == "matched" for check in result.checks)),
        _count("Integrity failures", len(result.integrity_failures)),
    ), rows=tuple(ResultRow(label=check.metric, detail=check.status.replace("_", " "),
                            evidence=_refs(check.evidence)) for check in result.checks) if _DOCUMENT_LIMIT.get() is not None else ())


def _trace(data: FinanceData, args: TraceArgs) -> ToolResult:
    result = trace_sources(data, (SourceRef(ref.worksheet, ref.row) for ref in args.references))
    refs = tuple(item.source for item in result.rows)
    report = data.report("source_evidence", result, None, (), len(result.rows),
                         "Resolve citation coordinates against original rows in the selected workbook.",
                         (), refs, warnings=("Some requested references could not be resolved.",) if result.missing else ())
    rows = [ResultRow(label=f"{row.source.worksheet} row {row.source.row}",
                      evidence=_refs((row.source,)),
                      detail=f"{len(row.cells)} stored cells · {len(row.review)} audit findings") for row in result.rows]
    if _DOCUMENT_LIMIT.get() is not None:
        rows.extend(ResultRow(label=cell.address, evidence=_refs((row.source,)))
                    for row in result.rows for cell in row.cells)
    return _result(report, "Workbook source evidence", (_count("Rows found", len(result.rows)),
                                                        _count("Rows missing", len(result.missing))),
                   rows=rows, assumptions=("Source coordinates are shown without raw cell values.",))


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    arguments: type[Contract]
    handler: Callable[[FinanceData, Contract], ToolResult]


class ToolRegistry:
    def __init__(self, database: Path, workbook: Path):
        self.database = database
        self.workbook = workbook
        self.definitions = {
            item.name: item for item in (
                ToolDefinition("sales", "POS sales, channels, orders, and net sales comparisons.", SalesArgs, _sales),
                ToolDefinition("outlets", "Comparable branch rankings and change by outlet.", OutletArgs, _outlets),
                ToolDefinition("aggregator", "Settlement deductions, bank payout matches, POS date bridge, and discrepancies.",
                               PayoutArgs, _payouts),
                ToolDefinition("payables", "Vendor bills, recorded payments and outstanding balances.", VendorArgs, _vendors),
                ToolDefinition("ageing", "Overdue, upcoming due dates, and ageing buckets.", AgeingArgs, _ageing),
                ToolDefinition("bank", "Posted bank movements and statement balances.", BankArgs, _bank),
                ToolDefinition("tender_variance", "Cash and UPI differences and tender offsets.", VarianceArgs, _variance),
                ToolDefinition("cash_flow", "Dated cash-flow scenario from a verified opening bank balance.", CashArgs, _cash),
                ToolDefinition("verify", "Independently compare the workbook and engine financial controls.", VerifyArgs,
                               lambda data, _: _verify(data, self.workbook, self.database)),
                ToolDefinition("source", "Resolve known worksheet and row coordinates to source evidence.", TraceArgs, _trace),
            )
        }
        self.tools = {name: self._langchain(item) for name, item in self.definitions.items()}

    def _langchain(self, definition: ToolDefinition) -> StructuredTool:
        def execute(**arguments) -> dict:
            with tracing_context(enabled=False):
                return self.invoke(definition.name, arguments).model_dump(mode="json")

        return StructuredTool.from_function(func=execute, name=definition.name, description=definition.description,
                                            args_schema=definition.arguments,
                                            handle_validation_error=lambda _: ToolResult(
                                                status="invalid", title="Invalid financial tool arguments."
                                            ).model_dump(mode="json"))

    def prepare(self, name: str, arguments: Mapping[str, object]) -> Contract:
        return self.definitions[name].arguments.model_validate(arguments)

    def context(self) -> ReportingContext:
        with open_finance(self.database) as data:
            return reporting_context(data)

    def invoke(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        if name not in self.definitions:
            return ToolResult(status="invalid", title="Unknown financial tool.")
        try:
            prepared = self.prepare(name, arguments)
            with open_finance(self.database) as data:
                result = self.definitions[name].handler(data, prepared)
                filters = []
                for field, labels in result.filters:
                    if labels and field in {"outlets", "vendors"}:
                        kind = "outlet" if field == "outlets" else "vendor"
                        dimensions = data.dimensions(kind)
                        labels = tuple(dimensions[key].label for key in data.resolve(kind, labels))
                    filters.append((field, labels))
                return result.model_copy(update={"filters": tuple(filters)})
        except UnavailablePeriod as error:
            return ToolResult(status="unavailable", title=str(error), cutoff=error.cutoff,
                              start=error.period.start, end=error.period.end)
        except (ValidationError, ValueError):
            return ToolResult(status="invalid", title="Check the selected dates, entities, and filters.")
        except (duckdb.Error, OSError):
            return ToolResult(status="failed", title="The financial data could not be read.")

    def validate_sources(self, results: Iterable[ToolResult]) -> bool:
        with open_finance(self.database) as data:
            results = tuple(results)
            if any(item.workbook_id != str(data.workbook_id) or item.cutoff != data.reporting_date
                   or item.currency != data.currency for item in results):
                return False
            if any(item.evidence_count < len(item.evidence) or (item.record_count > 0 and not item.evidence)
                   for item in results):
                return False
            refs = evidence(SourceRef(ref.worksheet, ref.row) for item in results
                            for ref in (*item.evidence, *(ref for row in item.rows for ref in row.evidence)))
            return not missing_sources(data, refs)

    def validate_result_scope(self, calls: tuple[tuple[str, Contract], ...], results: tuple[ToolResult, ...]) -> bool:
        """Check actual tool scope independently of the presentation code."""
        if len(calls) != len(results):
            return False
        with open_finance(self.database) as data:
            context = reporting_context(data)
            for (tool, args), result in zip(calls, results, strict=True):
                if not (isinstance(args, Contract) and tool in self.definitions):
                    return False
                if period := getattr(args, "period", None):
                    selected, _ = period.resolve(context)
                    if (selected.start, selected.end) != (result.start, result.end):
                        return False
                filters = dict(result.filters)
                baseline = getattr(args, "baseline", None)
                if baseline:
                    selected, _ = baseline.resolve(context)
                    if (selected.start, selected.end) != (result.baseline_start, result.baseline_end):
                        return False
                elif result.baseline_start or result.baseline_end:
                    return False
                if tool == "aggregator" and args.view != "sales_date_bridge":
                    basis = "payout_date" if args.view == "sales_and_paid" else args.basis
                    if filters.get("date_basis") != (basis,):
                        return False
                if tool == "bank" and _account_scope(args.account) != result.account_scope:
                    return False
                for field, kind in (("outlets", "outlet"), ("vendors", "vendor")):
                    values = getattr(args, field, ())
                    if values:
                        dimensions = data.dimensions(kind)
                        labels = {dimensions[key].label for key in data.resolve(kind, values)}
                        if labels != set(filters.get(field, ())):
                            return False
                for field in ("platforms", "channels", "vendor_categories", "invoice_categories", "direction", "category"):
                    values = getattr(args, field, ())
                    if isinstance(values, str):
                        values = (values,)
                    if values and {value.strip().casefold() for value in values} != {value.strip().casefold() for value in filters.get(field, ())}:
                        return False
        return True
