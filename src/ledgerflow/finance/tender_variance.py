"""Cash and UPI differences at the recorded outlet observation grain."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from uuid import UUID

from ledgerflow.finance.common import DateRange, Dimension, FinanceData, Report, SourceRef, ZERO, complete_sum, evidence, money_difference, money_sum
from ledgerflow.finance.sales import SalesQuery, sales_rows
from ledgerflow.ingestion.quality import identifier


@dataclass(frozen=True)
class VarianceQuery:
    period: DateRange | None = None
    outlets: tuple[str, ...] = ()


@dataclass(frozen=True)
class TenderAmounts:
    pos_cash: Decimal | None
    pos_upi: Decimal | None
    counted_cash: Decimal | None
    app_upi: Decimal | None

    def differences(self) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
        cash = _difference(self.counted_cash, self.pos_cash)
        upi = _difference(self.app_upi, self.pos_upi)
        return cash, upi, complete_sum((cash, upi))


@dataclass(frozen=True)
class VarianceObservation:
    day: date
    outlet: Dimension
    cashier: str | None
    tenders: TenderAmounts
    cash_difference: Decimal | None
    upi_difference: Decimal | None
    net_difference: Decimal | None
    classification: str
    reported_differences: tuple[Decimal | None, Decimal | None, Decimal | None]
    reported_control_matches: bool | None
    pos_matches: bool | None
    remarks: str | None
    source: SourceRef
    pos_evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class VarianceTotals:
    observations: int
    cash_difference: Decimal | None
    upi_difference: Decimal | None
    net_difference: Decimal | None
    cash_shortage: Decimal | None
    cash_overage: Decimal | None
    upi_shortage: Decimal | None
    upi_overage: Decimal | None
    offsets: int
    incomplete: int


@dataclass(frozen=True)
class PettyCashContext:
    day: date
    outlet: Dimension
    amount: Decimal
    entries: int
    missing_bill_count: int
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class VarianceAnalysis:
    totals: VarianceTotals
    observations: tuple[VarianceObservation, ...]
    by_outlet: tuple[tuple[Dimension, VarianceTotals], ...]
    petty_cash_context: tuple[PettyCashContext, ...]


def _difference(actual: Decimal | None, expected: Decimal | None) -> Decimal | None:
    return money_difference(actual, expected) if actual is not None and expected is not None else None


def _classify(cash: Decimal | None, upi: Decimal | None, net: Decimal | None) -> str:
    if cash is None or upi is None:
        return "incomplete"
    if cash == upi == ZERO:
        return "matched"
    if net == ZERO:
        return "offsetting tender variances"
    return "net shortage" if net < ZERO else "net overage"


def _totals(rows: list[VarianceObservation]) -> VarianceTotals:
    cash = [row.cash_difference for row in rows]
    upi = [row.upi_difference for row in rows]

    def magnitude(values: list[Decimal | None], shortage: bool) -> Decimal | None:
        if not values or None in values:
            return None
        return money_sum(value.copy_abs() for value in values if (value < ZERO if shortage else value > ZERO))

    return VarianceTotals(len(rows), complete_sum(cash), complete_sum(upi), complete_sum(row.net_difference for row in rows),
                          magnitude(cash, True), magnitude(cash, False), magnitude(upi, True), magnitude(upi, False),
                          sum(row.classification == "offsetting tender variances" for row in rows),
                          sum(row.classification == "incomplete" for row in rows))


def analyze_tender_variance(data: FinanceData, query: VarianceQuery = VarianceQuery()) -> Report[VarianceAnalysis]:
    locations = data.dimensions("outlet")
    selected = data.resolve("outlet", query.outlets)
    conditions, params = ["v.workbook_id = ?", "v.comparison_date <= ?"], [data.reporting_date]
    if query.period:
        conditions.append("v.comparison_date BETWEEN ? AND ?")
        params.extend((query.period.start, query.period.end))
    if selected:
        conditions.append("v.location_id IN (SELECT unnest(?::UUID[]))")
        params.append(list(selected))
    records = data.query(f"""
        SELECT v.comparison_date, v.location_id, v.source_location_label, v.cashier_label,
               v.pos_cash, v.pos_upi, v.counted_cash, v.app_upi,
               v.reported_cash_difference, v.reported_upi_difference, v.reported_net_difference,
               v.remarks, r.sheet_name, r.excel_row
        FROM ledgerflow.fact_cash_upi_variance v
        JOIN ledgerflow.raw_source_row r ON (v.workbook_id, v.source_row_id) = (r.workbook_id, r.source_row_id)
        WHERE {' AND '.join(conditions)} ORDER BY v.comparison_date, r.excel_row
    """, params)
    source_grain = Counter((day, location, identifier(cashier)) for day, location, _, cashier, *_ in records
                           if location is not None and identifier(cashier) is not None)
    if any(count > 1 for count in source_grain.values()):
        raise ValueError("Duplicate mapped outlet, day, and cashier variance records require source review.")
    period = query.period or (DateRange(records[0][0], records[-1][0]) if records else None)
    pos = defaultdict(list)
    if records:
        for row in sales_rows(data, SalesQuery(period, query.outlets)):
            pos[row.day, row.location_id].append(row)
    counts = Counter((row[0], row[1]) for row in records)
    observations, groups = [], defaultdict(list)
    for day, location_id, label, cashier, pc, pu, ac, au, rc, ru, rn, remarks, sheet, number in records:
        location = locations.get(location_id) or Dimension(None, None, label or "Unmapped outlet", "unmapped")
        amounts = TenderAmounts(pc, pu, ac, au)
        cash, upi, net = amounts.differences()
        reported = rc, ru, rn
        report_pairs = tuple(zip((cash, upi, net), reported, strict=True))
        disagreement = any(calculated is not None and stated is not None and calculated != stated for calculated, stated in report_pairs)
        matches = False if disagreement else (True if all(None not in pair for pair in report_pairs) else None)
        day_rows = pos[day, location_id] if location_id is not None and counts[day, location_id] == 1 else []
        expected_cash = complete_sum(row.cash for row in day_rows)
        expected_upi = complete_sum(row.upi for row in day_rows)
        cross_check = None if None in (pc, pu, expected_cash, expected_upi) else (pc, pu) == (expected_cash, expected_upi)
        observation = VarianceObservation(day, location, cashier, amounts, cash, upi, net, _classify(cash, upi, net),
                                         reported, matches, cross_check, remarks, SourceRef(sheet, number),
                                         evidence(row.source for row in day_rows))
        observations.append(observation)
        groups[location].append(observation)
    petty = defaultdict(list)
    for day, location_id, amount, bill_available, sheet, row in data.query("""
        SELECT p.payment_date,p.location_id,p.amount,p.bill_available,r.sheet_name,r.excel_row
        FROM ledgerflow.fact_petty_cash p
        JOIN ledgerflow.raw_source_row r ON (p.workbook_id, p.source_row_id) = (r.workbook_id, r.source_row_id)
        WHERE p.workbook_id = ? AND p.payment_date <= ?
    """, [data.reporting_date]):
        if location_id is not None and (day, location_id) in counts:
            petty[day, location_id].append((amount, bill_available, SourceRef(sheet, row)))
    context = tuple(PettyCashContext(day, locations[key], money_sum(item[0] for item in items), len(items),
                                    sum(item[1] is False for item in items), evidence(item[2] for item in items))
                    for (day, key), items in sorted(petty.items()))
    totals = _totals(observations)
    warnings = []
    if totals.incomplete or any(item.outlet.id is None for item in observations):
        warnings.append("Some observations have incomplete tender data or an unmapped outlet.")
    if any(item.reported_control_matches is False for item in observations):
        warnings.append("Some calculated variances differ from the recorded controls.")
    if any(item.reported_control_matches is None for item in observations):
        warnings.append("Some variance controls could not be compared because a value is missing.")
    if any(item.pos_matches is not True for item in observations):
        warnings.append("Some recorded POS figures lack a matching comparable outlet-day POS total.")
    if query.period is not None and query.period.end > data.reporting_date:
        warnings.append("The requested period extends past the workbook reporting date.")
    refs = [ref for item in observations for ref in (item.source, *item.pos_evidence)]
    refs.extend(ref for item in context for ref in item.evidence)
    result = VarianceAnalysis(totals, tuple(observations),
                              tuple((key, _totals(items)) for key, items in sorted(groups.items(), key=lambda item: item[0].label)), context)
    return data.report("cash_upi_variance", result, period, (("outlets", query.outlets),), len(observations),
                       "Subtract POS cash from counted cash and POS UPI from app UPI. Add the signed differences for the net variance.",
                       ("Cash-UPI variance", "Daily sales", "Petty cash", "Outlets"), refs, warnings=warnings,
                       assumptions=("The source contains variance observations, so an unobserved day has no established variance.",
                                    "Petty cash is displayed once per outlet and day as context. No amount is used to reduce the variance."))
