"""Dated, deterministic cash scenarios starting at a verified bank balance."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Context, Decimal, localcontext
from typing import Literal

from ledgerflow.finance.ageing import analyze_ageing
from ledgerflow.finance.aggregators import AggregatorReconciliation, PayoutStatus
from ledgerflow.finance.bank import BankQuery, analyze_bank
from ledgerflow.finance.common import DateRange, FinanceData, Report, SourceRef, ZERO, money_difference, money_sum
from ledgerflow.finance.payables import payable_rows


@dataclass(frozen=True)
class CashEvent:
    key: str
    day: date
    direction: Literal["inflow", "outflow"]
    amount: Decimal
    description: str
    origin: Literal["assumption", "pending settlement", "open vendor invoice"] = "assumption"
    evidence: tuple[SourceRef, ...] = ()

    def __post_init__(self) -> None:
        if not self.key.strip() or not self.description.strip():
            raise ValueError("Provide an event identifier and a description.")
        if not isinstance(self.day, date) or isinstance(self.day, datetime):
            raise ValueError("Supply a calendar date for cash events.")
        if self.direction not in ("inflow", "outflow"):
            raise ValueError("Cash event direction must be inflow or outflow.")
        if self.origin not in ("assumption", "pending settlement", "open vendor invoice"):
            raise ValueError("Use a recognized cash event origin.")
        if not isinstance(self.amount, Decimal) or not self.amount.is_finite() or not ZERO < self.amount < Decimal("1e16"):
            raise ValueError("Provide a positive, finite Decimal cash amount within DECIMAL(20,4).")
        with localcontext(Context(prec=38)):
            if self.amount != self.amount.quantize(Decimal("0.0001")):
                raise ValueError("Cash amounts must fit four decimal places without rounding.")


@dataclass(frozen=True)
class CashPlan:
    events: tuple[CashEvent, ...] = ()
    warnings: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CashDay:
    day: date
    deposits: Decimal
    withdrawals: Decimal
    closing_balance: Decimal
    events: tuple[CashEvent, ...]


@dataclass(frozen=True)
class CashScenario:
    account: str
    opening_balance: Decimal
    inflows: Decimal
    outflows: Decimal
    net_movement: Decimal
    closing_balance: Decimal
    minimum_daily_balance: Decimal
    first_negative_date: date | None
    days: tuple[CashDay, ...]


def _check_horizon(data: FinanceData, period: DateRange) -> None:
    if data.reporting_date == date.max or period.start != data.reporting_date + timedelta(days=1):
        raise ValueError("Start the scenario on the day after the workbook reporting date.")


def plan_scheduled_obligations(data: FinanceData, period: DateRange, *, pay_overdue_on_start: bool = False) -> CashPlan:
    """Build an explicit scenario using selected vendor balances and pending platform payouts."""
    _check_horizon(data, period)
    events, warnings = [], []
    deferred, missing = 0, 0
    for row in payable_rows(data):
        if row.outstanding is None:
            missing += 1
            continue
        if row.outstanding <= ZERO:
            continue
        due = row.due_date
        if due is None:
            missing += 1
            continue
        if due < period.start:
            if not pay_overdue_on_start:
                deferred += 1
                continue
            due = period.start
        if period.contains(due):
            events.append(CashEvent(f"vendor:{row.id}", due, "outflow", row.outstanding,
                                    f"Vendor invoice {row.invoice_number}", "open vendor invoice", (row.source,)))
    results = AggregatorReconciliation(data).reconcile().value.rows
    for result in results:
        row = result.settlement
        if result.status != PayoutStatus.PENDING:
            continue
        if row.payout_date is None:
            missing += 1
            continue
        amount = row.components.expected
        if period.contains(row.payout_date) and amount is not None and amount > ZERO:
            events.append(CashEvent(f"settlement:{row.id}", row.payout_date, "inflow", amount,
                                    f"Pending {row.platform} settlement {row.reference}", "pending settlement", (row.source,)))
    if deferred:
        warnings.append(f"{deferred} vendor invoices due before the scenario start have no payment event in this due-date scenario.")
    if missing:
        warnings.append(f"{missing} obligations or pending receipts lacked a usable date or amount.")
    warnings.append("Missing and short platform receipts are outside the scheduled inflows. Open vendor payment evidence remains in payables.")
    assumptions = (
        "Open supplier balances in the horizon are assumed to be paid on their due dates.",
        "Pending platform settlements in the horizon are assumed to arrive on their reported payout dates.",
        "All selected events are assumed to use the scenario bank account.",
    )
    if pay_overdue_on_start:
        assumptions += ("Supplier balances due before the scenario start are assumed paid on its first day.",)
    return CashPlan(tuple(sorted(events, key=lambda item: (item.day, item.key))), tuple(warnings), assumptions)


def plan_overdue_payments(data: FinanceData, period: DateRange) -> CashPlan:
    """Project only balances overdue at the verified cutoff, paid on the first day."""
    _check_horizon(data, period)
    ageing = analyze_ageing(data)
    if ageing.value.overdue is None:
        raise ValueError("Overdue invoice balances are unavailable for this scenario.")
    events = tuple(CashEvent(f"vendor:{item.invoice.id}", period.start, "outflow", item.invoice.outstanding,
                             "Pay overdue invoice", "open vendor invoice", item.invoice.evidence)
                   for item in ageing.value.oldest_overdue)
    return CashPlan(events, ageing.warnings, (
        "Supplier bills overdue at the workbook cutoff are paid on day one.",
        "This payment-only scenario excludes all other receipts and payments.",
    ))


def simulate_cash_flow(data: FinanceData, period: DateRange, plan: CashPlan = CashPlan(), *,
                       account: str | None = None) -> Report[CashScenario]:
    _check_horizon(data, period)
    counts = Counter(item.key.strip().casefold() for item in plan.events)
    if any(count > 1 for count in counts.values()):
        raise ValueError("Duplicate cash event identifiers could count an obligation twice.")
    if any(not period.contains(item.day) for item in plan.events):
        raise ValueError("Each cash event must fall within the scenario horizon.")
    snapshot = DateRange(data.reporting_date, data.reporting_date)
    bank = analyze_bank(data, BankQuery(snapshot, account=account))
    eligible = [item for item in bank.value.accounts if item.verified and item.closing is not None]
    if len(eligible) != 1:
        raise ValueError("Select one bank account with a verified closing balance on the workbook reporting date.")
    opening = eligible[0]
    day_events = defaultdict(list)
    for item in plan.events:
        day_events[item.day].append(item)
    day, balance, days = period.start, opening.closing, []
    while True:
        events = tuple(sorted(day_events[day], key=lambda item: item.key))
        incoming = money_sum(item.amount for item in events if item.direction == "inflow")
        outgoing = money_sum(item.amount for item in events if item.direction == "outflow")
        balance = money_sum((balance, money_difference(incoming, outgoing)))
        days.append(CashDay(day, incoming, outgoing, balance, events))
        if day == period.end:
            break
        day += timedelta(days=1)
    inflows = money_sum(item.deposits for item in days)
    outflows = money_sum(item.withdrawals for item in days)
    result = CashScenario(opening.account, opening.closing, inflows, outflows, money_difference(inflows, outflows), balance,
                          min(item.closing_balance for item in days),
                          next((item.day for item in days if item.closing_balance < ZERO), None), tuple(days))
    event_refs = tuple(ref for item in plan.events for ref in item.evidence)
    sources = tuple(dict.fromkeys(("Bank statement", "Bank accounts", *(ref.worksheet for ref in event_refs), "scenario events")))
    return data.report("cash_flow_simulation", result, period, (("account", (opening.account,)),), len(plan.events),
                       "Roll forward the verified opening balance by explicit dated inflows and outflows.",
                       sources, (*opening.evidence, *event_refs),
                       assumptions=("Balances are end-of-day scenario values. Only listed movements are included.", *plan.assumptions),
                       warnings=plan.warnings, verification="scenario_from_verified_opening")
