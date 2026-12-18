"""Settlement reconciliation, POS sales attribution, and bank credit coverage."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Iterable, Literal
from uuid import UUID

from ledgerflow.finance.bank_evidence import BankLink, reviewed_allocations
from ledgerflow.finance.common import (DateRange, Dimension, FinanceData, Report, SourceRef, ZERO, complete_sum,
                                       evidence, money_difference, money_sum, rounded_money_product, select_labels)
from ledgerflow.finance.sales import SalesGroup, SalesQuery, group_sales, periods_within_coverage, sales_coverage, verify_pos_grain
from ledgerflow.ingestion.quality import identifier
from ledgerflow.ingestion.reconciliation import bank_narration_tokens


PayoutBasis = Literal["settlement_period", "payout_date", "bank_posting_date"]


class PayoutStatus(StrEnum):
    RECONCILED = "fully_reconciled"
    PENDING = "pending_payout"
    SHORT = "short_payment"
    EXCESS = "excess_payment"
    MISSING_CREDIT = "missing_bank_credit"
    TIMING = "timing_difference"
    UNRESOLVED = "unresolved_discrepancy"


@dataclass(frozen=True)
class PayoutQuery:
    period: DateRange | None = None
    platforms: tuple[str, ...] = ()
    outlets: tuple[str, ...] = ()
    basis: PayoutBasis = "settlement_period"


@dataclass(frozen=True)
class SettlementComponents:
    net_sales: Decimal | None
    commission: Decimal | None
    commission_gst: Decimal | None
    penalties: Decimal | None
    advertising: Decimal | None
    tds: Decimal | None

    @property
    def expected(self) -> Decimal | None:
        deductions = complete_sum((self.commission, self.commission_gst, self.penalties, self.advertising, self.tds))
        return None if self.net_sales is None or deductions is None else money_difference(self.net_sales, deductions)


@dataclass(frozen=True)
class Settlement:
    id: UUID
    platform: str
    outlet: Dimension
    restaurant_id: str | None
    reference: str
    period: DateRange
    payout_date: date | None
    utr: str | None
    source_status: str | None
    components: SettlementComponents
    reported_expected: Decimal
    recorded_receipt: Decimal | None
    source: SourceRef
    mapping_evidence: tuple[SourceRef, ...] = ()


@dataclass(frozen=True)
class PosDay:
    date: date
    sales: Decimal
    commission: Decimal | None
    tax: Decimal | None
    penalties: Decimal | None
    source: SourceRef


@dataclass(frozen=True)
class SettlementResult:
    settlement: Settlement
    bank_links: tuple[BankLink, ...]
    verified_credit: Decimal | None
    confirmed_difference: Decimal | None
    status: PayoutStatus
    reason: str
    daily_pos_matches: bool
    daily_tax_reproduced: bool
    crosses_months: bool
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class PayoutTotals:
    rows: tuple[SettlementResult, ...]
    components: SettlementComponents
    expected_payout: Decimal | None
    recorded_receipts: Decimal | None
    recorded_receipt_count: int
    total_verified_credit: Decimal | None
    verified_credit_in_period: Decimal | None
    verified_settlements: int
    pending_expected: Decimal | None
    missing_unpaid_expected: Decimal | None
    confirmed_shortfall: Decimal | None
    confirmed_excess: Decimal | None
    verified_pos_settlements: int
    rounded_tax_settlements: int
    statuses: dict[PayoutStatus, int]
    verified_credit_for_selected_settlements: Decimal | None = None


@dataclass(frozen=True)
class SaleDateBridge:
    pos_sales: Decimal | None
    pos_sales_in_period_verified: Decimal | None
    pos_sales_without_supported_settlement: Decimal | None
    attributable_components: SettlementComponents
    expected_for_sales_period: Decimal | None
    whole_settlements_for_sales_period: Decimal | None
    sales_rows: int
    supported_sales_rows: int
    cross_boundary_settlements: int
    unallocated_settlements: int
    unallocated_deductions: Decimal | None
    slices: tuple[SalesSettlementSlice, ...]
    unallocated_advertising: Decimal | None = None
    unallocated_tds: Decimal | None = None


@dataclass(frozen=True)
class SalesSettlementSlice:
    settlement_reference: str
    platform: str
    outlet: Dimension
    period: DateRange
    components: SettlementComponents | None
    evidence: tuple[SourceRef, ...]


def _matches_bank(settlement: Settlement, link: BankLink) -> bool:
    token = identifier(settlement.utr)
    return (link.allocation_balanced and link.movement_amount is not None and token is not None
            and (token == identifier(link.bank_reference) or token in bank_narration_tokens(link.narration or "")))


def classify_settlement(settlement: Settlement, links: tuple[BankLink, ...], cutoff: date) -> tuple[PayoutStatus, Decimal | None, Decimal | None, str]:
    receipt, expected = settlement.recorded_receipt, settlement.components.expected
    unique = len({link.movement_id for link in links}) == len(links)
    supported = unique and all(link.posting_date <= cutoff and _matches_bank(settlement, link) for link in links)
    credit = complete_sum(link.allocated_amount for link in links) if supported else None
    # A linked amount and the workbook receipt must agree before cash is treated as verified for a settlement.
    verified = credit if credit is not None and credit == receipt else None
    if expected is None or expected != settlement.reported_expected:
        return PayoutStatus.UNRESOLVED, verified, None, "Expected payout components are incomplete or differ from the settlement control."
    if receipt is None:
        if links:
            return PayoutStatus.UNRESOLVED, None, None, "A bank allocation exists without a recorded receipt."
        if settlement.payout_date and settlement.payout_date > cutoff:
            return PayoutStatus.PENDING, None, None, "Scheduled payout is beyond the snapshot date."
        if settlement.payout_date is None and identifier(settlement.source_status) not in {"not received", "pending - not yet due"}:
            return PayoutStatus.UNRESOLVED, None, None, "The payout schedule and receipt are both unavailable."
        if settlement.payout_date is None and identifier(settlement.source_status) == "pending - not yet due":
            return PayoutStatus.PENDING, None, None, "Source marks this settlement pending without a payout date."
        return PayoutStatus.MISSING_CREDIT, None, None, "A scheduled payout has no recorded or verified credit at the cutoff."
    if not links:
        return PayoutStatus.MISSING_CREDIT, None, None, "The recorded receipt has no verified bank link."
    if verified is None:
        return PayoutStatus.UNRESOLVED, None, None, "The bank allocation, reference, or amount does not support the recorded receipt."
    difference = money_difference(verified, expected)
    if difference < ZERO:
        return PayoutStatus.SHORT, verified, difference, "Verified bank receipt is below expected payout."
    if difference > ZERO:
        return PayoutStatus.EXCESS, verified, difference, "Verified bank receipt is above expected payout."
    if settlement.payout_date is None:
        return PayoutStatus.RECONCILED, verified, difference, "Amounts agree. The reported payout date is unavailable for a timing comparison."
    if any(link.posting_date != settlement.payout_date for link in links):
        return PayoutStatus.TIMING, verified, difference, "Amount matches and bank posting occurred on a different date."
    return PayoutStatus.RECONCILED, verified, difference, "Expected payout, recorded receipt, and bank credit agree."


class AggregatorReconciliation:
    """Reuse one set of snapshot rows for multiple settlement and sales-date queries."""

    def __init__(self, data: FinanceData):
        self.data = data
        self._settlements = self._read_settlements()
        self._platforms = tuple(sorted({row.platform.strip().lower() for row in self._settlements}
                                       | {platform.strip().lower() for platform, in data.query("""
                                           SELECT DISTINCT platform FROM ledgerflow.dim_platform_outlet WHERE workbook_id = ?
                                       """)}))
        self._daily = self._read_pos()
        self._links = reviewed_allocations(data, "payout")
        self._settlement_days = {row.id: self._pos_days(row) for row in self._settlements}
        self._pos_claims = Counter(day.source for days in self._settlement_days.values() for day in days)
        self._results = {row.id: self._verify(row) for row in self._settlements}

    def _read_settlements(self) -> list[Settlement]:
        locations = self.data.dimensions("outlet")
        rows = self.data.query("""
            SELECT p.payout_id, p.source_platform, m.location_id, p.source_restaurant_id, p.settlement_id,
                   p.period_start, p.period_end, p.reported_payout_date, p.utr, p.source_status,
                   p.net_order_value, p.commission, p.commission_gst, p.penalties, p.ads_promotions, p.tds,
                   p.expected_payout, p.amount_received, r.sheet_name, r.excel_row, mr.sheet_name, mr.excel_row
            FROM ledgerflow.fact_aggregator_payout p
            LEFT JOIN ledgerflow.dim_platform_outlet m
                   ON m.workbook_id = p.workbook_id AND m.platform_outlet_id = p.platform_outlet_id
                  AND lower(trim(m.platform)) = lower(trim(p.source_platform))
                  AND lower(trim(m.restaurant_id)) = lower(trim(p.source_restaurant_id))
            JOIN ledgerflow.raw_source_row r ON r.workbook_id = p.workbook_id AND r.source_row_id = p.source_row_id
            LEFT JOIN ledgerflow.raw_source_row mr ON mr.workbook_id = m.workbook_id AND mr.source_row_id = m.source_row_id
            WHERE p.workbook_id = ? ORDER BY p.period_start, r.excel_row
        """)
        settlements = []
        keys = set()
        for key, platform, location, restaurant, ref, start, end, payout_date, utr, status, *fields in rows:
            business_key = identifier(platform), identifier(ref)
            if business_key in keys:
                raise ValueError("Duplicate normalized aggregator settlement references require source review.")
            keys.add(business_key)
            mapping = (SourceRef(*fields[10:12]),) if fields[10] is not None else ()
            settlements.append(Settlement(
                key, platform, locations.get(location) or Dimension(None, None, restaurant or "Unmapped outlet", "unmapped"),
                restaurant, ref, DateRange(start, end), payout_date, utr, status,
                SettlementComponents(*fields[:6]), fields[6], fields[7], SourceRef(*fields[8:10]), mapping,
            ))
        return settlements

    def _read_pos(self) -> dict[tuple[UUID | None, str], list[PosDay]]:
        rows = self.data.query("""
            SELECT f.location_id, lower(trim(f.channel)), f.sale_date, f.net_sales, f.aggregator_commission, f.commission_gst,
                   f.penalties, r.sheet_name, r.excel_row
            FROM ledgerflow.fact_daily_sale f JOIN ledgerflow.raw_source_row r USING (workbook_id, source_row_id)
            WHERE f.workbook_id = ? AND f.sale_date <= ? ORDER BY f.sale_date, r.excel_row
        """, [self.data.reporting_date])
        verify_pos_grain((location, day, platform) for location, platform, day, *_ in rows)
        output = defaultdict(list)
        for location, platform, day, sales, commission, tax, penalties, sheet, row in rows:
            output[location, platform].append(PosDay(day, sales, commission, tax, penalties, SourceRef(sheet, row)))
        return dict(output)

    def _pos_days(self, row: Settlement) -> list[PosDay]:
        if row.outlet.id is None:
            return []
        return [item for item in self._daily.get((row.outlet.id, row.platform.strip().lower()), ()) if row.period.contains(item.date)]

    def _verify(self, row: Settlement) -> SettlementResult:
        links = self._links.get(row.id, ())
        status, credit, gap, reason = classify_settlement(row, links, self.data.reporting_date)
        pos = self._settlement_days[row.id]
        unique_days = len({day.date for day in pos}) == len(pos) == (row.period.end - row.period.start).days + 1
        original = row.components
        matches = unique_days and all(self._pos_claims[day.source] == 1 for day in pos) and all(
            expected is not None and complete_sum(values) == expected for values, expected in (
            ((day.sales for day in pos), original.net_sales), ((day.commission for day in pos), original.commission),
            ((day.tax for day in pos), original.commission_gst), ((day.penalties for day in pos), original.penalties),
        ))
        rounded = matches and all(day.commission is not None and day.tax is not None
                                  and rounded_money_product(day.commission, Decimal("0.18")) == day.tax for day in pos)
        cross = (row.period.start.year, row.period.start.month) != (row.period.end.year, row.period.end.month)
        refs = evidence((row.source, *row.mapping_evidence, *(link.source for link in links), *(day.source for day in pos)))
        return SettlementResult(row, links, credit, gap, status, reason, matches, rounded, cross, refs)

    def _selected(self, query: PayoutQuery) -> list[SettlementResult]:
        platforms = select_labels(query.platforms, self._platforms, "aggregator")
        outlets = self.data.resolve("outlet", query.outlets)
        if query.basis not in ("settlement_period", "payout_date", "bank_posting_date"):
            raise ValueError("Use settlement_period, payout_date, or bank_posting_date.")
        if query.basis != "settlement_period" and query.period is None:
            raise ValueError("Specify a reporting period for a payout or bank posting date query.")
        output = []
        for item in self._results.values():
            row, period = item.settlement, query.period
            if platforms and row.platform.strip().lower() not in platforms or outlets and row.outlet.id not in outlets:
                continue
            if period:
                if query.basis == "settlement_period" and (row.period.start > period.end or row.period.end < period.start):
                    continue
                if query.basis == "payout_date" and not period.contains(row.payout_date):
                    continue
                if query.basis == "bank_posting_date" and (item.verified_credit is None or not any(period.contains(x.posting_date) for x in item.bank_links)):
                    continue
            output.append(item)
        return output

    def reconcile(self, query: PayoutQuery = PayoutQuery()) -> Report[PayoutTotals]:
        return self._report(self._selected(query), query)

    def grouped(self, query: PayoutQuery = PayoutQuery(), *, by_outlet: bool = False) -> tuple[Report[PayoutTotals], ...]:
        groups = defaultdict(list)
        for item in self._selected(query):
            row = item.settlement
            groups[row.platform, row.outlet if by_outlet else None].append(item)
        return tuple(self._report(items, query, *key) for key, items in sorted(groups.items(), key=lambda group: (
                     group[0][0], group[0][1].label if group[0][1] else "", str(group[0][1].id) if group[0][1] else "")))

    def _report(self, rows: list[SettlementResult], query: PayoutQuery, platform: str | None = None,
                outlet: Dimension | None = None) -> Report[PayoutTotals]:
        period = query.period
        components = _sum_components(item.settlement.components for item in rows)
        recorded = [item.settlement.recorded_receipt for item in rows if item.settlement.recorded_receipt is not None]
        bank = [item for item in rows if item.verified_credit is not None]
        scoped_bank = [link.allocated_amount for item in bank for link in item.bank_links if period and period.contains(link.posting_date)]
        verified_in_period = complete_sum(scoped_bank)
        cohort_credit = complete_sum(item.verified_credit for item in bank)
        verified_credit = verified_in_period if query.basis == "bank_posting_date" else cohort_credit
        unpaid = (PayoutStatus.PENDING, PayoutStatus.MISSING_CREDIT)
        outstanding = {status: [item.settlement.components.expected for item in rows
                                if item.status == status and item.settlement.recorded_receipt is None] for status in unpaid}
        differences = [item.confirmed_difference for item in rows if item.confirmed_difference is not None]
        totals = PayoutTotals(tuple(rows), components, components.expected, complete_sum(recorded), len(recorded),
                             verified_credit, verified_in_period, len(bank),
                             complete_sum(outstanding[PayoutStatus.PENDING]), complete_sum(outstanding[PayoutStatus.MISSING_CREDIT]),
                             money_sum(n.copy_negate() for n in differences if n < ZERO) if differences else None,
                             money_sum(n for n in differences if n > ZERO) if differences else None,
                             sum(item.daily_pos_matches for item in rows), sum(item.daily_tax_reproduced for item in rows),
                             dict(Counter(item.status for item in rows)), cohort_credit)
        warnings = []
        if len(bank) < len(rows):
            warnings.append("Bank-verified receipts cover a subset of settlements. Inspect pending and missing-credit categories separately.")
        if any(item.settlement.outlet.id is None for item in rows):
            warnings.append("Some settlements have no verified outlet mapping.")
        if any(not item.daily_pos_matches for item in rows):
            warnings.append("Some POS daily rollups do not fully support their settlement components.")
        if any(item.status in {PayoutStatus.UNRESOLVED, PayoutStatus.SHORT, PayoutStatus.EXCESS} for item in rows):
            warnings.append("Some settlements need review for a payout or evidence difference.")
        if period and period.end > self.data.reporting_date:
            warnings.append("The requested period extends past the bank evidence cutoff.")
        filters = (("platforms", query.platforms), ("outlets", query.outlets), ("date_basis", (query.basis,)))
        if platform:
            filters += (("platform_group", (platform,)),)
        if outlet:
            filters += (("outlet_group", (outlet.code or outlet.label,)),)
        return self.data.report("aggregator_reconciliation", totals, period, filters, len(rows),
                                "Subtract commission, commission GST, penalties, ads and TDS from settlement net order sales. Compare recorded receipts with verified bank allocations.",
                                ("Aggregator payouts", "Daily sales", "Outlets", "Bank statement"),
                                (ref for item in rows for ref in item.evidence), warnings=warnings, assumptions=(
                                    "Settlement amounts use the whole selected settlement. On a bank-posting query, verified credit uses in-period postings.",
                                    "Recorded and verified cash totals describe covered receipts. Pending or missing receipts remain blank on their settlement records.",
                                ))

    def sales(self, query: PayoutQuery) -> Report[tuple[SalesGroup, ...]]:
        """Use the query's dates as POS sales dates, grouped by platform and outlet."""
        requested = select_labels(query.platforms, self._platforms, "aggregator")
        channels = requested or self._platforms
        if not channels:
            raise ValueError("The workbook has no aggregator settlement channels.")
        return group_sales(self.data, SalesQuery(query.period, query.outlets, channels), by_outlet=True, by_channel=True)

    def sales_period_bridge(self, query: PayoutQuery) -> Report[SaleDateBridge]:
        if query.period is None:
            raise ValueError("Specify a sales-date period for settlement attribution.")
        period = query.period
        platforms = select_labels(query.platforms, self._platforms, "aggregator") or self._platforms
        outlets = self.data.resolve("outlet", query.outlets)
        selected = [item for (loc, platform), days in self._daily.items() if platform in platforms and (not outlets or loc in outlets)
                    for item in days if period.contains(item.date)]
        results = self._selected(PayoutQuery(period, query.platforms, query.outlets))
        supported, whole, advertising, tds, slices, blocked = set(), [], [], [], [], 0
        for item in results:
            row = item.settlement
            days = self._settlement_days[row.id]
            overlap = DateRange(max(period.start, row.period.start), min(period.end, row.period.end))
            local = [day for day in days if overlap.contains(day.date)]
            refs = evidence((row.source, *row.mapping_evidence, *(day.source for day in local)))
            if not item.daily_pos_matches:
                blocked += 1
                slices.append(SalesSettlementSlice(row.reference, row.platform, row.outlet, overlap, None, refs))
                continue
            supported.update(day.source for day in local)
            inside = overlap == row.period
            if inside:
                whole.append(row.components)
            else:
                advertising.append(row.components.advertising)
                tds.append(row.components.tds)
            slice_amounts = SettlementComponents(
                complete_sum(day.sales for day in local), complete_sum(day.commission for day in local),
                complete_sum(day.tax for day in local), complete_sum(day.penalties for day in local),
                row.components.advertising if inside or row.components.advertising == ZERO else None,
                row.components.tds if inside or row.components.tds == ZERO else None,
            )
            slices.append(SalesSettlementSlice(row.reference, row.platform, row.outlet, overlap, slice_amounts, refs))
        covered = [day for day in selected if day.source in supported]
        uncovered = [day for day in selected if day.source not in supported]
        base = _sum_components(item.components for item in slices if item.components is not None)
        unallocated = complete_sum((*advertising, *tds))
        within_coverage = periods_within_coverage(sales_coverage(self.data), period)
        expected = base.expected if within_coverage and not blocked and not uncovered else None
        metrics = SaleDateBridge(complete_sum(day.sales for day in selected), complete_sum(day.sales for day in covered),
                                 complete_sum(day.sales for day in uncovered) if uncovered else ZERO if selected else None,
                                 base, expected, _sum_components(whole).expected, len(selected), len(covered),
                                 sum(not (period.contains(item.settlement.period.start) and period.contains(item.settlement.period.end))
                                 for item in results), blocked, unallocated, tuple(slices),
                                 complete_sum(advertising), complete_sum(tds))
        warnings = []
        if not within_coverage:
            warnings.append("Part of the requested sales period falls outside the POS reporting dates.")
        if uncovered or blocked:
            warnings.append("Some POS sales or settlements have insufficient or overlapping coverage for sales-date attribution.")
        if any(amount != ZERO for amount in (*advertising, *tds)):
            warnings.append("Advertising or TDS for settlements crossing the boundary has no supported daily allocation.")
        return self.data.report("aggregator_sales_date_bridge", metrics, period, (("platforms", query.platforms), ("outlets", query.outlets)),
                                len(selected), "Match complete, non-overlapping daily POS components to settlement windows. Keep unsupported charges and cash on their original basis.",
                                ("Daily sales", "Aggregator payouts", "Outlets"),
                                (*[day.source for day in selected], *[ref for item in slices for ref in item.evidence]), warnings=warnings,
                                assumptions=("Daily commission GST is checked at the workbook's 18% rate with half-up rounding to cents.",))


def _sum_components(rows: Iterable[SettlementComponents]) -> SettlementComponents:
    items = tuple(rows)
    return SettlementComponents(*(complete_sum(getattr(item, field) for item in items) for field in SettlementComponents.__dataclass_fields__))
