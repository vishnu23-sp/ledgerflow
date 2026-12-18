"""Accounts payable at the workbook reporting date."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
import json
from typing import Literal
from uuid import UUID

from ledgerflow.finance.bank_evidence import BankLink, reviewed_allocations
from ledgerflow.finance.common import (DateRange, Dimension, FinanceData, Report, SourceRef, ZERO, complete_sum,
                                       evidence, money_difference, money_sum, select_labels)
from ledgerflow.ingestion.quality import identifier


class InvoiceStatus(StrEnum):
    PAID = "fully_paid"
    PARTIAL = "partially_paid"
    UNPAID = "unpaid"
    ADJUSTMENT = "credit_or_adjustment"
    UNKNOWN = "unknown"


class PaymentEvidence(StrEnum):
    VERIFIED = "bank_verified"
    NO_PAYMENT = "no_recorded_payment"
    MISSING_REFERENCE = "missing_payment_reference"
    DISCREPANCY = "payment_discrepancy"
    UNVERIFIED = "unverified_payment"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PayablesQuery:
    invoice_period: DateRange | None = None
    reporting_date: date | None = None
    vendors: tuple[str, ...] = ()
    outlets: tuple[str, ...] = ()
    vendor_categories: tuple[str, ...] = ()
    invoice_categories: tuple[str, ...] = ()
    invoice_statuses: tuple[InvoiceStatus, ...] = ()
    payment_statuses: tuple[PaymentEvidence, ...] = ()

    @property
    def filters(self) -> tuple:
        return (("vendors", self.vendors), ("outlets", self.outlets),
                ("vendor_categories", self.vendor_categories), ("invoice_categories", self.invoice_categories),
                ("invoice_statuses", tuple(str(item) for item in self.invoice_statuses)),
                ("payment_statuses", tuple(str(item) for item in self.payment_statuses)))


@dataclass(frozen=True)
class InvoiceBalance:
    id: UUID
    invoice_number: str
    vendor: Dimension
    outlet: Dimension
    invoice_category: str | None
    invoice_date: date | None
    due_date: date | None
    invoice_total: Decimal
    recorded_paid: Decimal | None
    outstanding: Decimal | None
    reported_balance: Decimal | None
    status: InvoiceStatus
    payment_reference: str | None
    payment_evidence: PaymentEvidence
    verified_paid: Decimal | None
    bank_links: tuple[BankLink, ...]
    review_codes: tuple[str, ...]
    source: SourceRef
    review_evidence: tuple[SourceRef, ...] = ()

    @property
    def evidence(self) -> tuple[SourceRef, ...]:
        return evidence((self.source, *(link.source for link in self.bank_links), *self.review_evidence))


@dataclass(frozen=True)
class PayableTotals:
    invoice_total: Decimal | None
    recorded_paid: Decimal | None
    outstanding: Decimal | None
    positive_outstanding: Decimal | None
    bank_verified_paid: Decimal | None
    open_invoices: int
    vendors_with_outstanding: int
    invoice_statuses: dict[InvoiceStatus, int]
    payment_evidence: dict[PaymentEvidence, int]


@dataclass(frozen=True)
class PayableGroup:
    key: Dimension | str
    totals: PayableTotals
    record_count: int
    evidence: tuple[SourceRef, ...]


@dataclass(frozen=True)
class PayablesResult:
    totals: PayableTotals
    invoices: tuple[InvoiceBalance, ...]
    groups: tuple[PayableGroup, ...]
    workbook_outstanding_control: Decimal | None


PAYABLE_SOURCES = ("Purchase invoices", "Vendors", "Outlets", "Bank statement", "Vendor payables", "Summary")
PAYABLE_ASSUMPTIONS = ("The invoice date filter selects bills. Balances and cumulative paid amounts remain as of the workbook reporting date.",
                       "Verified paid amounts come from allocated bank debits. They do not replace the supplier ledger's recorded paid amounts.")


def classify_invoice(total: Decimal, paid: Decimal | None) -> tuple[InvoiceStatus, Decimal | None]:
    if paid is None:
        return InvoiceStatus.UNKNOWN, None
    balance = money_difference(total, paid)
    if total < ZERO or paid < ZERO or balance < ZERO:
        return InvoiceStatus.ADJUSTMENT, balance
    if balance == ZERO:
        return InvoiceStatus.PAID, balance
    return (InvoiceStatus.UNPAID if paid == ZERO else InvoiceStatus.PARTIAL), balance


def payment_evidence(paid: Decimal | None, reference: str | None, links: tuple[BankLink, ...],
                     issues: tuple[str, ...], cutoff: date) -> tuple[PaymentEvidence, Decimal | None]:
    token = identifier(reference)
    if "vendor_payment_group_amount_difference" in issues:
        return PaymentEvidence.DISCREPANCY, None
    if paid is None or paid < ZERO:
        return PaymentEvidence.UNKNOWN, None
    if paid == ZERO:
        return (PaymentEvidence.DISCREPANCY, None) if links else (PaymentEvidence.NO_PAYMENT, ZERO)
    if token is None:
        return PaymentEvidence.MISSING_REFERENCE, None
    if not links:
        return PaymentEvidence.UNVERIFIED, None
    valid = len({link.movement_id for link in links}) == len(links) and all(
        link.allocation_balanced and link.posting_date <= cutoff and identifier(link.bank_reference) == token for link in links
    )
    if not valid or money_sum(link.allocated_amount for link in links) != paid:
        return PaymentEvidence.DISCREPANCY, None
    return PaymentEvidence.VERIFIED, paid


def payable_totals(rows: list[InvoiceBalance]) -> PayableTotals:
    open_rows = [row for row in rows if row.outstanding is not None and row.outstanding > ZERO]
    return PayableTotals(complete_sum(row.invoice_total for row in rows), complete_sum(row.recorded_paid for row in rows),
                         complete_sum(row.outstanding for row in rows),
                         complete_sum(max(row.outstanding, ZERO) if row.outstanding is not None else None for row in rows),
                         complete_sum(row.verified_paid for row in rows if row.verified_paid is not None), len(open_rows),
                         len({row.vendor.id for row in open_rows if row.vendor.id is not None}),
                         dict(Counter(row.status for row in rows)), dict(Counter(row.payment_evidence for row in rows)))


def payable_rows(data: FinanceData, query: PayablesQuery = PayablesQuery()) -> list[InvoiceBalance]:
    if query.reporting_date is not None and query.reporting_date != data.reporting_date:
        raise ValueError("Historical or later invoice balances are unavailable. Use the workbook reporting date.")
    vendors, locations = data.dimensions("vendor"), data.dimensions("outlet")
    vendor_ids = data.resolve("vendor", query.vendors)
    outlet_ids = data.resolve("outlet", query.outlets)
    vendor_categories = select_labels(query.vendor_categories, (entry.kind for entry in vendors.values()), "vendor category")
    categories = (select_labels(query.invoice_categories, (item[0] for item in data.query("""
        SELECT DISTINCT category FROM ledgerflow.fact_purchase_invoice WHERE workbook_id = ? AND category IS NOT NULL
    """)), "invoice category") if query.invoice_categories else ())
    statuses = {InvoiceStatus(item) for item in query.invoice_statuses}
    checks = {PaymentEvidence(item) for item in query.payment_statuses}
    predicates = ["p.workbook_id = ?", "(p.invoice_date IS NULL OR p.invoice_date <= ?)"]
    params = [data.reporting_date]
    if query.invoice_period:
        predicates.append("p.invoice_date BETWEEN ? AND ?")
        params.extend((query.invoice_period.start, query.invoice_period.end))
    for field, ids in (("vendor_id", vendor_ids), ("location_id", outlet_ids)):
        if ids:
            predicates.append(f"p.{field} IN (SELECT unnest(?::UUID[]))")
            params.append(list(ids))
    if categories:
        predicates.append("lower(trim(p.category)) IN (SELECT unnest(?::VARCHAR[]))")
        params.append(list(categories))
    rows = data.query(f"""
        SELECT p.purchase_invoice_id, p.vendor_invoice_no, p.vendor_id, p.source_vendor_name,
               p.location_id, p.source_bill_to, p.category, p.invoice_date, p.due_date, p.invoice_total,
               p.amount_paid, p.reported_balance_due, p.payment_ref, p.source_row_id, r.sheet_name, r.excel_row
        FROM ledgerflow.fact_purchase_invoice p JOIN ledgerflow.raw_source_row r USING (workbook_id, source_row_id)
        WHERE {' AND '.join(predicates)} ORDER BY p.invoice_date NULLS LAST, r.excel_row
    """, params)
    links = reviewed_allocations(data, "purchase_invoice")
    issues = defaultdict(list)
    for source_id, code, note in data.query("""
        SELECT source_row_id, issue_code, resolution_note FROM ledgerflow.audit_data_issue
        WHERE workbook_id = ? AND status = 'open'
          AND issue_code IN ('payment_evidence_missing', 'vendor_payment_group_amount_difference', 'vendor_debit_precedes_invoice')
        ORDER BY issue_code
    """):
        issues[source_id].append((code, note))
    results = []
    for key, invoice, supplier, vendor_label, location, outlet_label, category, issued, due, total, paid, reported, ref, source_id, sheet, row in rows:
        vendor = vendors.get(supplier) or Dimension(None, None, vendor_label or "Unmapped vendor", "unmapped")
        if vendor_categories and vendor.kind.strip().lower() not in vendor_categories:
            continue
        outlet = locations.get(location) or Dimension(None, None, outlet_label or "Unmapped location", "unmapped")
        notes = issues.get(source_id, ())
        review = tuple(dict.fromkeys(code for code, _ in notes))
        status, balance = classify_invoice(total, paid)
        bank = links.get(key, ())
        verified, amount_verified = payment_evidence(paid, ref, bank, review, data.reporting_date)
        if statuses and status not in statuses or checks and verified not in checks:
            continue
        results.append(InvoiceBalance(key, invoice, vendor, outlet, category, issued, due, total, paid, balance, reported,
                                      status, ref, verified, amount_verified, bank, review, SourceRef(sheet, row),
                                      evidence(source for _, note in notes for source in _review_evidence(note))))
    return results


def _review_evidence(note: str | None) -> tuple[SourceRef, ...]:
    """Task 1.10 candidate evidence remains separate from approved bank links."""
    if not note or not note.lstrip().startswith("{"):
        return ()
    try:
        review = json.loads(note)
    except json.JSONDecodeError:
        return ()
    entries = review.get("evidence")
    if not isinstance(entries, list):
        return ()
    return tuple(SourceRef(item["worksheet"], item["row"]) for item in entries if isinstance(item, dict)
                 and isinstance(item.get("worksheet"), str) and type(item.get("row")) is int and item["row"] > 0)


def payable_warnings(rows: list[InvoiceBalance], query: PayablesQuery, cutoff: date) -> list[str]:
    warnings = []
    if any(row.outstanding is None for row in rows):
        warnings.append("Some outstanding balances are unavailable because recorded paid amounts are missing.")
    if any(row.reported_balance is not None and row.outstanding is not None and row.outstanding != row.reported_balance for row in rows):
        warnings.append("Some computed balances differ from their reported invoice balance controls.")
    if any(row.recorded_paid and row.payment_evidence != PaymentEvidence.VERIFIED for row in rows):
        warnings.append("Some recorded payments lack full bank verification. Inspect the individual payment evidence.")
    if any(row.vendor.id is None or row.outlet.id is None for row in rows):
        warnings.append("Some invoices have unmapped vendors or locations and remain in the totals.")
    if any(row.invoice_date is None for row in rows):
        warnings.append("Some snapshot balances have an unknown invoice date.")
    if query.invoice_period and query.invoice_period.end > cutoff:
        warnings.append("The invoice filter extends past the workbook reporting date.")
    return warnings


def analyze_payables(data: FinanceData, query: PayablesQuery = PayablesQuery(), *,
                     group_by: Literal["vendor", "outlet", "vendor_category", "invoice_category"] = "vendor") -> Report[PayablesResult]:
    if group_by not in ("vendor", "outlet", "vendor_category", "invoice_category"):
        raise ValueError("Choose a vendor, outlet, vendor category, or invoice category grouping.")
    rows = payable_rows(data, query)
    groups = defaultdict(list)
    for row in rows:
        key = {"vendor": row.vendor, "outlet": row.outlet, "vendor_category": row.vendor.kind,
               "invoice_category": row.invoice_category or "Unclassified"}[group_by]
        groups[key].append(row)
    output = tuple(sorted((PayableGroup(key, payable_totals(items), len(items), evidence(ref for row in items for ref in row.evidence))
                           for key, items in groups.items()), key=lambda item: (item.totals.outstanding is None,
                           (item.totals.outstanding or ZERO).copy_negate(),
                           item.key.label if isinstance(item.key, Dimension) else item.key)))
    totals = payable_totals(rows)
    control = None
    refs = [ref for row in rows for ref in row.evidence]
    warnings = payable_warnings(rows, query, data.reporting_date)
    if query.invoice_period is None and not any(items for _, items in query.filters):
        controls = data.query("""
            SELECT reported_value, r.sheet_name, r.excel_row FROM ledgerflow.control_reported_metric c
            JOIN ledgerflow.raw_source_row r USING (workbook_id, source_row_id)
            WHERE c.workbook_id = ? AND lower(c.metric_name) = 'vendor payables outstanding'
              AND r.sheet_name = 'Summary' AND c.as_of_date = ?
        """, [data.reporting_date])
        if len(controls) == 1:
            control, sheet, row = controls[0]
            refs.append(SourceRef(sheet, row))
            if totals.outstanding != control:
                warnings.append("Calculated outstanding differs from the workbook Summary control.")
    return data.report("vendor_payables", PayablesResult(totals, tuple(rows), output, control), query.invoice_period, query.filters,
                       len(rows), "Subtract cumulative recorded payments from each tax-inclusive invoice total and sum the remaining balances.",
                       PAYABLE_SOURCES, refs, warnings=warnings, assumptions=PAYABLE_ASSUMPTIONS)
