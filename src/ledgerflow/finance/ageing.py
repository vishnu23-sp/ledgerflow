"""Age recorded vendor balances relative to a documented reference date."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum

from ledgerflow.finance.common import Dimension, FinanceData, Report, SourceRef, ZERO, complete_sum, evidence, money_sum
from ledgerflow.finance.payables import (
    PAYABLE_ASSUMPTIONS, PAYABLE_SOURCES, InvoiceBalance, PayablesQuery, payable_rows, payable_warnings,
)
from ledgerflow.ingestion.reconciliation import aging_bucket


class AgeBucket(StrEnum):
    NOT_YET_DUE = "Not yet due"
    FROM_1_TO_30 = "Overdue 1-30 days"
    FROM_31_TO_60 = "Overdue 31-60 days"
    FROM_61_TO_90 = "Overdue 61-90 days"
    OVER_90 = "Overdue 90+ days"
    UNCLASSIFIED = "Unclassified"


@dataclass(frozen=True)
class AgedInvoice:
    invoice: InvoiceBalance
    bucket: AgeBucket
    days_overdue: int | None


@dataclass(frozen=True)
class BucketTotal:
    bucket: AgeBucket
    amount: Decimal | None
    invoice_count: int
    unknown_balance_count: int


@dataclass(frozen=True)
class VendorAgeing:
    vendor: Dimension
    overdue: Decimal
    overdue_count: int
    greatest_days_overdue: int
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class AgeingResult:
    age_on: date
    outstanding: Decimal | None
    known_outstanding: Decimal | None
    overdue: Decimal | None
    not_yet_due: Decimal | None
    unclassified: Decimal | None
    overdue_invoice_count: int
    bucket_totals: tuple[BucketTotal, ...]
    balances_reconcile: bool | None
    oldest_overdue: tuple[AgedInvoice, ...]
    vendor_priorities: tuple[VendorAgeing, ...]
    due_today: tuple[AgedInvoice, ...]
    upcoming: tuple[AgedInvoice, ...]
    upcoming_amount: Decimal | None
    unclassified_invoices: tuple[AgedInvoice, ...]
    projected: bool


def age_invoice(invoice: InvoiceBalance, age_on: date) -> AgedInvoice | None:
    balance = invoice.outstanding
    if balance == ZERO:
        return None
    if balance is None or balance < ZERO or invoice.due_date is None:
        return AgedInvoice(invoice, AgeBucket.UNCLASSIFIED, None)
    days = (age_on - invoice.due_date).days
    return AgedInvoice(invoice, AgeBucket(aging_bucket(invoice.due_date, age_on)), max(days, 0))


def analyze_ageing(data: FinanceData, query: PayablesQuery = PayablesQuery(), *, age_on: date | None = None,
                   upcoming_days: int = 7) -> Report[AgeingResult]:
    date_used = data.reporting_date if age_on is None else age_on
    if not isinstance(date_used, date) or isinstance(date_used, datetime):
        raise ValueError("Supply a calendar date for invoice ageing.")
    if date_used < data.reporting_date:
        raise ValueError("Historical ageing requires a historical payable snapshot.")
    if type(upcoming_days) is not int or not 0 <= upcoming_days <= (date.max - date_used).days:
        raise ValueError("Upcoming days must be nonnegative and within calendar bounds.")
    projected = date_used > data.reporting_date
    records = payable_rows(data, query)
    aged = [item for row in records if (item := age_invoice(row, date_used)) is not None]
    overdue = sorted((item for item in aged if item.days_overdue and item.days_overdue > 0),
                     key=lambda item: (-item.days_overdue, item.invoice.outstanding.copy_negate(), item.invoice.source.row))
    due_today = tuple(item for item in aged if item.bucket == AgeBucket.NOT_YET_DUE and item.invoice.due_date == date_used)
    upcoming = tuple(sorted((item for item in aged if item.bucket == AgeBucket.NOT_YET_DUE
                             and date_used < item.invoice.due_date <= date_used + timedelta(days=upcoming_days)),
                            key=lambda item: (item.invoice.due_date, item.invoice.source.row)))
    priorities = _vendor_priorities(overdue)
    buckets = tuple(_bucket_total(aged, bucket, bool(records)) for bucket in AgeBucket)
    known_balance = money_sum(bucket.amount for bucket in buckets) if records else None
    known_expected = money_sum(row.outstanding for row in records if row.outstanding is not None) if records else None
    complete_balance = complete_sum(row.outstanding for row in records)
    reconciled = known_balance == complete_balance if complete_balance is not None else None
    metrics = AgeingResult(date_used, complete_balance, known_expected,
                           money_sum(item.invoice.outstanding for item in overdue) if records else None,
                           buckets[0].amount, buckets[-1].amount, len(overdue), buckets, reconciled,
                           tuple(overdue), priorities, due_today, upcoming,
                           money_sum(item.invoice.outstanding for item in upcoming) if records else None,
                           tuple(item for item in aged if item.bucket == AgeBucket.UNCLASSIFIED), projected)
    warnings = payable_warnings(records, query, data.reporting_date)
    if metrics.unclassified_invoices:
        warnings.append("Unclassified balances or credits appear separately. Unknown balances cannot be summed.")
    if known_balance != known_expected:
        warnings.append("Ageing bucket amounts do not add up to known outstanding balances.")
    if projected:
        warnings.append("This is a later-date scenario. It holds workbook balances fixed and assumes no subsequent payments.")
    filters = (*query.filters, ("age_on", (date_used.isoformat(),)), ("upcoming_days", (str(upcoming_days),)))
    return data.report("vendor_invoice_ageing", metrics, query.invoice_period, filters, len(records),
                       "Apply the workbook's ageing boundaries to positive remaining balances using the due date and ageing date.",
                       PAYABLE_SOURCES, (ref for row in records for ref in row.evidence), warnings=warnings,
                       assumptions=(*PAYABLE_ASSUMPTIONS, "Due today is not yet overdue. The upcoming window starts tomorrow."))


def _bucket_total(aged: list[AgedInvoice], bucket: AgeBucket, has_records: bool) -> BucketTotal:
    selected = [item.invoice.outstanding for item in aged if item.bucket == bucket]
    known = money_sum(amount for amount in selected if amount is not None) if has_records else None
    return BucketTotal(bucket, known, len(selected), selected.count(None))


def _vendor_priorities(overdue: list[AgedInvoice]) -> tuple[VendorAgeing, ...]:
    groups = {}
    for item in overdue:
        groups.setdefault(item.invoice.vendor, []).append(item)
    result = [VendorAgeing(vendor, money_sum(item.invoice.outstanding for item in rows), len(rows),
                          max(item.days_overdue for item in rows), evidence(ref for item in rows for ref in item.invoice.evidence))
              for vendor, rows in groups.items()]
    return tuple(sorted(result, key=lambda item: (item.overdue.copy_negate(), -item.greatest_days_overdue, item.vendor.label)))
