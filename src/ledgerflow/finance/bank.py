"""Bank statement movements and balance controls at the posting-date grain."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
from typing import Literal
from uuid import UUID

from ledgerflow.finance.bank_evidence import reviewed_allocations
from ledgerflow.finance.common import DateRange, FinanceData, Report, SourceRef, ZERO, evidence, money_difference, money_sum
from ledgerflow.ingestion.quality import identifier


@dataclass(frozen=True)
class BankQuery:
    period: DateRange | None = None
    account: str | None = None
    direction: Literal["credit", "debit"] | None = None
    category: str | None = None


@dataclass(frozen=True)
class BankMovement:
    id: UUID
    account_id: UUID
    posting_date: date
    value_date: date | None
    reference: str | None
    narration: str | None
    deposit: Decimal | None
    withdrawal: Decimal | None
    reported_balance: Decimal | None
    source: SourceRef
    category: str
    category_basis: str

    @property
    def net(self) -> Decimal:
        return money_difference(self.deposit or ZERO, self.withdrawal or ZERO)


@dataclass(frozen=True)
class BankFlow:
    credits: Decimal | None
    debits: Decimal | None
    net: Decimal | None
    count: int


@dataclass(frozen=True)
class BankAccountBalance:
    account: str
    coverage: DateRange | None
    opening: Decimal | None
    closing: Decimal | None
    statement_closing: Decimal | None
    verified: bool
    missing_balances: tuple[SourceRef, ...]
    balance_differences: tuple[SourceRef, ...]
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class BankAnalysis:
    flow: BankFlow
    accounts: tuple[BankAccountBalance, ...]
    movements: tuple[BankMovement, ...]
    by_category: tuple[tuple[str, BankFlow], ...]
    by_posting_date: tuple[tuple[date, BankFlow], ...]


def _kind(narration: str | None, credit: bool, reviewed: set[str]) -> tuple[str, str]:
    if len(reviewed) == 1:
        return next(iter(reviewed)), "reviewed allocation"
    if reviewed:
        return "Unclassified credit" if credit else "Unclassified debit", "conflicting allocations"
    words = tuple(re.findall(r"[A-Z0-9]+", (narration or "").upper()))
    prefixes = (("UPI", "SETTLEMENT"), ("MERCHANT", "SETTL"), ("CASH", "DEP"), ("CASH", "DEPOSIT")) if credit else (
        ("SI", "RENT"), ("BILLPAY", "BESCOM"), ("BULK", "SALARY"), ("GST", "CHALLAN"), ("CHGS", "ACCOUNT"),
    )
    categories = ("UPI settlement", "Card settlement", "Cash deposit", "Cash deposit") if credit else (
        "Rent", "Electricity", "Payroll", "GST payment", "Bank charges",
    )
    for prefix, category in zip(prefixes, categories, strict=True):
        if words[:len(prefix)] == prefix:
            return category, "statement narration"
    return "Unclassified credit" if credit else "Unclassified debit", "unresolved purpose"


def _movements(data: FinanceData) -> list[BankMovement]:
    purpose = defaultdict(set)
    for document, description in (("payout", "Aggregator payout"), ("purchase_invoice", "Vendor payment")):
        for links in reviewed_allocations(data, document).values():
            for item in links:
                if item.allocation_balanced:
                    purpose[item.movement_id].add(description)
    rows = data.query("""
        SELECT b.bank_transaction_id, b.account_id, b.transaction_date, b.value_date, b.bank_reference,
               b.narration, b.deposit, b.withdrawal, b.reported_balance, r.sheet_name, r.excel_row
        FROM ledgerflow.fact_bank_transaction b
        JOIN ledgerflow.raw_source_row r ON (b.workbook_id, b.source_row_id) = (r.workbook_id, r.source_row_id)
        WHERE b.workbook_id = ? AND b.transaction_date <= ? ORDER BY r.sheet_name, r.excel_row
    """, [data.reporting_date])
    return [BankMovement(*row[:-2], SourceRef(*row[-2:]), *_kind(row[5], row[6] is not None, purpose[row[0]])) for row in rows]


def _flow(rows: list[BankMovement], known: bool) -> BankFlow:
    if not rows and not known:
        return BankFlow(None, None, None, 0)
    credits = money_sum(row.deposit for row in rows if row.deposit is not None)
    debits = money_sum(row.withdrawal for row in rows if row.withdrawal is not None)
    return BankFlow(credits, debits, money_difference(credits, debits), len(rows))


def _account_balance(account: str, rows: list[BankMovement], controls: list[tuple[date, Decimal, SourceRef]],
                     period: DateRange | None) -> BankAccountBalance:
    opening_values = {(day, amount) for day, amount, _ in controls}
    refs = [ref for _, _, ref in controls]
    if len(opening_values) != 1 or not rows or period is None:
        return BankAccountBalance(account, None, None, None, None, False, (), (), evidence(refs))
    first, initial = next(iter(opening_values))
    days = [row.posting_date for row in rows]
    if first > min(days) or days != sorted(days):
        return BankAccountBalance(account, None, None, None, None, False, (), (), evidence(refs))
    coverage = DateRange(first, days[-1])
    balance, beginning, recorded = initial, initial, None
    missing, differences = [], []
    for row in rows:
        if row.posting_date > period.end:
            break
        refs.append(row.source)
        balance = money_sum((balance, row.net))
        if row.posting_date < period.start:
            beginning = balance
        recorded = row.reported_balance
        if recorded is None:
            missing.append(row.source)
        elif recorded != balance:
            differences.append(row.source)
    starts_in_coverage, ends_in_coverage = coverage.contains(period.start), coverage.contains(period.end)
    return BankAccountBalance(account, coverage, beginning if starts_in_coverage else None, balance if ends_in_coverage else None,
                              recorded if ends_in_coverage else None,
                              starts_in_coverage and ends_in_coverage and not (missing or differences),
                              tuple(missing), tuple(differences), evidence(refs))


def analyze_bank(data: FinanceData, query: BankQuery = BankQuery()) -> Report[BankAnalysis]:
    if query.direction not in (None, "credit", "debit"):
        raise ValueError("Choose credit or debit as the bank direction.")
    accounts = dict(data.query("SELECT account_id, account_label FROM ledgerflow.dim_account WHERE workbook_id = ? ORDER BY account_label"))
    selected = [key for key, name in accounts.items() if not query.account or identifier(query.account) in (identifier(name), str(key))]
    if query.account and len(selected) != 1:
        raise ValueError("Select one bank account by its label or ID.")
    all_movements = _movements(data)
    account_rows = defaultdict(list)
    for row in all_movements:
        account_rows[row.account_id].append(row)
    opening_rows = data.query("""
        SELECT c.metric_name, c.scope_label, c.as_of_date, c.reported_value, r.sheet_name, r.excel_row
        FROM ledgerflow.control_reported_metric c JOIN ledgerflow.raw_source_row r USING (workbook_id, source_row_id)
        WHERE c.workbook_id = ? AND c.metric_name IN ('statement opening balance', 'account opening balance')
          AND c.as_of_date IS NOT NULL AND c.unit = 'currency'
    """)
    controls = defaultdict(list)
    for kind, scope, day, amount, sheet, row in opening_rows:
        if identifier(scope):
            candidates = [key for key, name in accounts.items() if identifier(name) == identifier(scope)]
        elif kind == "statement opening balance":
            candidates = list(account_rows)
        else:
            candidates = []
        if len(candidates) == 1:
            controls[candidates[0]].append((day, amount, SourceRef(sheet, row)))
    all_selected = [row for row in all_movements if row.account_id in selected]
    period = query.period
    if period is None and all_selected:
        transaction_start = min(row.posting_date for row in all_selected)
        anchors = [day for key in selected if account_rows[key] for day, _, _ in controls[key]]
        period = DateRange(min([transaction_start, *anchors]), max(row.posting_date for row in all_selected))
    balances = tuple(_account_balance(accounts[key], account_rows[key], controls[key], period) for key in selected)
    rows = [row for row in all_selected if (period is None or period.contains(row.posting_date))
            and (query.direction is None or (row.deposit is not None) == (query.direction == "credit"))
            and (query.category is None or identifier(row.category) == identifier(query.category))]
    if query.category and identifier(query.category) not in {identifier(row.category) for row in all_movements}:
        raise ValueError(f"Unknown bank category: {query.category!r}.")
    active = [balance for balance in balances if balance.coverage]
    covered = bool(active) and all(period and balance.coverage.contains(period.start) and balance.coverage.contains(period.end) for balance in active)
    by_kind, by_day = defaultdict(list), defaultdict(list)
    for row in rows:
        by_kind[row.category].append(row)
        by_day[row.posting_date].append(row)
    result = BankAnalysis(_flow(rows, covered), balances, tuple(rows),
                          tuple((key, _flow(items, True)) for key, items in sorted(by_kind.items())),
                          tuple((key, _flow(items, True)) for key, items in sorted(by_day.items())))
    warnings = []
    if not covered:
        warnings.append("The requested dates have incomplete statement coverage.")
    if any(not balance.verified for balance in active):
        warnings.append("One or more opening or running balances could not be verified for the period.")
    if len(active) < len(selected):
        warnings.append("Some selected account or collection-route labels lack a covered bank statement.")
    if any(row.category.startswith("Unclassified") for row in rows):
        warnings.append("Some movements have an unverified purpose and remain in the totals.")
    filters = tuple((name, (value,)) for name, value in (("account", query.account), ("direction", query.direction),
                                                        ("category", query.category)) if value is not None)
    return data.report("bank_transactions", result, period, filters, len(rows),
                       "Sum posted credits and debits once by statement row. Roll balances forward from the evidenced opening balance.",
                       ("Bank statement", "Bank accounts", "reviewed allocations"),
                       (*[row.source for row in rows], *[ref for balance in balances for ref in balance.evidence]), warnings=warnings,
                       assumptions=("Date filters use posting dates. Account balances include every covered movement regardless of activity filters.",))
