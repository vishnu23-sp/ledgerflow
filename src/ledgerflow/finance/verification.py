"""Compare financial-engine results with independently calculated Excel controls."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Context, Decimal, localcontext
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
from uuid import UUID

from ledgerflow.db import open_database
from ledgerflow.db.verify import verify_snapshot
from ledgerflow.finance.ageing import analyze_ageing
from ledgerflow.finance.aggregators import AggregatorReconciliation, PayoutQuery
from ledgerflow.finance.bank import analyze_bank
from ledgerflow.finance.cash_flow import plan_scheduled_obligations, simulate_cash_flow
from ledgerflow.finance.common import DateRange, FinanceData, SourceRef, evidence, month_period
from ledgerflow.finance.outlets import rank_outlets
from ledgerflow.finance.payables import analyze_payables
from ledgerflow.finance.sales import SalesQuery, group_sales, summarize_sales
from ledgerflow.finance.tender_variance import analyze_tender_variance
from ledgerflow.ingestion.explore import read_workbook, sections
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT


ZERO = Decimal(0)


@dataclass(frozen=True)
class CalculationCheck:
    metric: str
    workbook_value: object
    engine_value: object
    evidence: tuple[SourceRef, ...]

    @property
    def status(self) -> str:
        if self.workbook_value is None:
            return "unavailable"
        return "matched" if self.workbook_value == self.engine_value else "difference"


@dataclass
class CalculationVerification:
    workbook_id: UUID
    workbook_sha256: str
    integrity_failures: tuple[str, ...]
    checks: list[CalculationCheck] = field(default_factory=list)

    def check(self, metric: str, expected: object, actual: object, refs=()) -> None:
        self.checks.append(CalculationCheck(metric, expected, actual, evidence(refs)))

    @property
    def verified(self) -> bool:
        return not self.integrity_failures and bool(self.checks) and all(check.status == "matched" for check in self.checks)


def verify_calculations(workbook: Path, database: Path) -> CalculationVerification:
    blob = workbook.read_bytes()
    sheets = read_workbook(blob)
    digest = sha256(blob).hexdigest()
    with open_database(database, read_only=True) as connection, localcontext(Context(prec=38)):
        integrity = verify_snapshot(connection, sheets, digest)
        data = FinanceData(connection, integrity.workbook_id)
        report = CalculationVerification(data.workbook_id, digest, tuple(integrity.failures))
        sales = _records(sheets, "Daily sales")
        payouts = _records(sheets, "Aggregator payouts")
        purchases = _records(sheets, "Purchase invoices")
        bank = _records(sheets, "Bank statement")
        _verify_sales(data, report, sales, _records(sheets, "Outlets"))
        _verify_payouts(data, report, payouts, bank)
        _verify_payables(data, report, purchases)
        closing = _verify_bank(data, report, bank, sheets)
        _verify_variance(data, report, _records(sheets, "Cash-UPI variance"))
        _verify_scenario(data, report, closing, payouts, purchases)
    return report


def _records(sheets, name: str) -> list[tuple[SourceRef, dict]]:
    block, = sections(sheets[name], RESTAURANT_LAYOUT[name])
    return [(SourceRef(name, row.number), {heading: row.cell(column).effective_value
                                         for column, heading in enumerate(block.headings, 1)}) for row in block.records]


def _decimal(value) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _total(values, *, empty=ZERO):
    values = tuple(values)
    return None if None in values else sum(values, empty)


def _day(value) -> date | None:
    return value.date() if isinstance(value, datetime) else value if isinstance(value, date) else None


def _key(value) -> str:
    return str(value or "").strip().casefold()


def _verify_sales(data: FinanceData, report: CalculationVerification, rows, outlets) -> None:
    rows = [(ref, row) for ref, row in rows if _day(row["Date"]) and _day(row["Date"]) <= data.reporting_date]
    refs = [ref for ref, _ in rows]
    total = summarize_sales(data).value
    report.check("POS net sales", _total(_decimal(row["Net sales"]) for _, row in rows), total.net_sales, refs)
    report.check("POS orders", _total(_decimal(row["Orders"]) for _, row in rows), total.orders, refs)
    monthly = defaultdict(list)
    for ref, row in rows:
        monthly[_day(row["Date"]).replace(day=1)].append(_decimal(row["Net sales"]))
    report.check("POS monthly net sales", {key: _total(items) for key, items in monthly.items()},
                 {item.period.start: item.metrics.net_sales for item in group_sales(data, grain="month").value}, refs)
    month = month_period(data.reporting_date.year, data.reporting_date.month)
    outlet = defaultdict(list)
    ranking = rank_outlets(data, SalesQuery(month)).value
    restaurant_labels = {_key(row["Outlet code"]) for _, row in outlets if row["Outlet code"]
                         and not any(kind in _key(row["Format"]) for kind in ("central kitchen", "staff canteen"))}
    for ref, row in rows:
        if month.contains(_day(row["Date"])) and _key(row["Outlet code"]) in restaurant_labels:
            outlet[_key(row["Outlet code"])].append(_decimal(row["Net sales"]))
    report.check("Latest month outlet net sales used for rankings", {key: _total(items) for key, items in outlet.items()},
                 {_key(item.sales.outlet.code): item.sales.metrics.net_sales for item in ranking.rows if item.rank is not None},
                 (*[ref for ref, row in rows if month.contains(_day(row["Date"]))], *[ref for ref, _ in outlets]))


def _verify_payouts(data: FinanceData, report: CalculationVerification, payouts, bank) -> None:
    engine = AggregatorReconciliation(data)
    groups = defaultdict(list)
    deposits = defaultdict(list)
    for ref, row in bank:
        if row["Deposit (Cr)"] is not None and _day(row["Txn date"]) <= data.reporting_date:
            tokens = set(re.findall(r"[a-z0-9]+", _key(row["Narration"]))) | {_key(row["Ref no"])}
            for token in tokens - {""}:
                deposits[token].append((ref, _decimal(row["Deposit (Cr)"])))
    for ref, row in payouts:
        paid_on = _day(row["Payout date"])
        if paid_on:
            groups[row["Aggregator"], paid_on.replace(day=1)].append((ref, row))
    claimed = defaultdict(list)
    matches = {}
    utrs = defaultdict(int)
    for _, row in payouts:
        if token := _key(row["UTR"]):
            utrs[token] += 1
    for ref, row in payouts:
        token = _key(row["UTR"])
        received = _decimal(row["Amount received"])
        hits = deposits[token]
        if token and utrs[token] == 1 and received is not None and hits and sum(item[1] for item in hits) == received:
            matches[ref] = hits
            for bank_ref, _ in hits:
                claimed[bank_ref].append(ref)
    for (platform, month), items in sorted(groups.items()):
        actual = engine.reconcile(PayoutQuery(month_period(month.year, month.month), (platform,), basis="payout_date")).value
        refs = [ref for ref, _ in items]
        expected = []
        verified = {}
        verified_settlements = 0
        for ref, row in items:
            fees = _total(_decimal(row[key]) for key in ("Commission", "GST on commission (18%)", "Penalties", "Ads / promotions", "TDS 194-O"))
            sales = _decimal(row["Net order value"])
            expected.append(sales - fees if None not in (sales, fees) else None)
            hits = matches.get(ref, [])
            if hits and all(len(claimed[bank_ref]) == 1 for bank_ref, _ in hits):
                verified_settlements += 1
                verified.update(hits)
        period = f"{platform} {month:%Y-%m}"
        report.check(f"{period} expected payouts", _total(expected), actual.expected_payout, refs)
        # Compare both amount and count, including months without a receipt.
        raw_receipts = [_decimal(row["Amount received"]) for _, row in items if row["Amount received"] is not None]
        report.check(f"{period} recorded receipts", (len(raw_receipts), sum(raw_receipts, ZERO)),
                     (actual.recorded_receipt_count, actual.recorded_receipts or ZERO), refs)
        report.check(f"{period} bank-verified receipts", (verified_settlements, sum(verified.values(), ZERO)),
                     (actual.verified_settlements, actual.verified_credit_for_selected_settlements or ZERO), (*refs, *verified))


def _verify_payables(data: FinanceData, report: CalculationVerification, rows) -> None:
    payable = analyze_payables(data).value.totals
    ageing = analyze_ageing(data).value
    balances = defaultdict(lambda: ZERO)
    total, paid, overdue = ZERO, ZERO, ZERO
    buckets = [ZERO] * 6
    for ref, row in rows:
        issued = _day(row["Invoice date"])
        if issued is not None and issued > data.reporting_date:
            continue
        gross, settled = _decimal(row["Invoice total"]), _decimal(row["Amount paid"])
        if gross is None or settled is None:
            report.check(f"Complete payable amounts at row {ref.row}", None, (gross, settled), (ref,))
            continue
        balance, due = gross - settled, _day(row["Due date"])
        balances[_key(row["Vendor ID"])] += balance
        total += gross
        paid += settled
        days = (data.reporting_date - due).days if due else None
        if balance > ZERO and days is not None:
            index = sum(days > threshold for threshold in (0, 30, 60, 90))
            buckets[index] += balance
            if days > 0:
                overdue += balance
        else:
            buckets[-1] += balance
    refs = [ref for ref, _ in rows]
    report.check("Purchase invoice totals and recorded payments", (total, paid), (payable.invoice_total, payable.recorded_paid), refs)
    report.check("Vendor outstanding and vendor count", (total - paid, sum(value > ZERO for value in balances.values())),
                 (payable.outstanding, payable.vendors_with_outstanding), refs)
    report.check("Ageing buckets and overdue total", (tuple(buckets), overdue),
                 (tuple(bucket.amount for bucket in ageing.bucket_totals), ageing.overdue), refs)


def _verify_bank(data: FinanceData, report: CalculationVerification, rows, sheets) -> Decimal | None:
    statement, = sections(sheets["Bank statement"], RESTAURANT_LAYOUT["Bank statement"])
    opening = [(_decimal(statement.field(row, "Balance").effective_value), SourceRef("Bank statement", row.number))
               for row in statement.summary_rows if _key(statement.field(row, "Narration").effective_value) == "opening balance"]
    if len(opening) != 1 or opening[0][0] is None:
        report.check("Unique numeric bank opening control", None, len(opening))
        return None
    balance, opening_ref = opening[0]
    source_errors, credits, debits = [], ZERO, ZERO
    usable = [(ref, row) for ref, row in rows if _day(row["Txn date"]) and _day(row["Txn date"]) <= data.reporting_date]
    for ref, row in usable:
        incoming, outgoing = _decimal(row["Deposit (Cr)"]) or ZERO, _decimal(row["Withdrawal (Dr)"]) or ZERO
        credits += incoming
        debits += outgoing
        balance += incoming - outgoing
        if balance != _decimal(row["Balance"]):
            source_errors.append(ref)
    actual = analyze_bank(data).value
    refs = [opening_ref, *(ref for ref, _ in usable)]
    report.check("Bank statement movement totals", (credits, debits, len(usable)),
                 (actual.flow.credits, actual.flow.debits, actual.flow.count), refs)
    candidates = [item for item in actual.accounts if item.verified]
    report.check("Bank rolling balances and closing control", ((), balance),
                 (tuple(source_errors), candidates[0].closing if len(candidates) == 1 else None), refs)
    return balance


def _verify_variance(data: FinanceData, report: CalculationVerification, rows) -> None:
    expected = {}
    for ref, row in rows:
        if _day(row["Date"]) and _day(row["Date"]) <= data.reporting_date:
            a, b, c, d = (_decimal(row[key]) for key in ("Cash counted at closing", "Cash as per POS",
                                                       "UPI as per payment app report", "UPI as per POS"))
            cash, upi = (a - b if None not in (a, b) else None), (c - d if None not in (c, d) else None)
            expected[ref] = (cash, upi, cash + upi if None not in (cash, upi) else None)
    current = analyze_tender_variance(data).value
    actual = {item.source: (item.cash_difference, item.upi_difference, item.net_difference) for item in current.observations}
    different = {ref for ref in expected.keys() | actual.keys() if expected.get(ref) != actual.get(ref)}
    report.check("Tender variance rows and independent differences", (len(expected), ()),
                 (len(actual), tuple(sorted(different))), expected.keys())
    report.check("Tender variance totals", tuple(_total(items) for items in zip(*expected.values())),
                 (current.totals.cash_difference, current.totals.upi_difference, current.totals.net_difference), expected.keys())


def _verify_scenario(data: FinanceData, report: CalculationVerification, opening: Decimal | None, payouts, purchases) -> None:
    if opening is None or (date.max - data.reporting_date).days < 7:
        report.check("Seven-day cash scenario with an opening balance", None, None)
        return
    start = data.reporting_date + timedelta(days=1)
    window = DateRange(start, start + timedelta(days=6))
    flows = defaultdict(lambda: ZERO)
    refs = []
    for ref, row in payouts:
        day, amount = _day(row["Payout date"]), _decimal(row["Payout expected"])
        if window.contains(day) and amount is not None and amount > ZERO and _key(row["Status"]) == "pending - not yet due":
            flows[day] += amount
            refs.append(ref)
    for ref, row in purchases:
        day = _day(row["Due date"])
        total, paid = _decimal(row["Invoice total"]), _decimal(row["Amount paid"])
        if window.contains(day) and None not in (total, paid) and total > paid:
            flows[day] -= total - paid
            refs.append(ref)
    expected, balance = [], opening
    for offset in range(7):
        balance += flows[start + timedelta(days=offset)]
        expected.append(balance)
    plan = plan_scheduled_obligations(data, window)
    result = simulate_cash_flow(data, window, plan).value
    report.check("Seven-day cash scenario closing balances", tuple(expected), tuple(day.closing_balance for day in result.days), refs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    result = verify_calculations(args.workbook, args.database)
    print(json.dumps({"verified": result.verified, "checks": len(result.checks),
                      "integrity_failures": result.integrity_failures,
                      "findings": [{"metric": item.metric, "status": item.status, "workbook": item.workbook_value,
                                    "engine": item.engine_value} for item in result.checks if item.status != "matched"]}, default=str, indent=2))
    if not result.verified:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
