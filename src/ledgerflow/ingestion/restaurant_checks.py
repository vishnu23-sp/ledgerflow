"""Scope and business rules for auditing the restaurant workbook export."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
import re
from typing import Any

from ledgerflow.ingestion.explore import Row, Section, Sheet, explore, row_signature, sections
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import (
    Audit, CENT, ZERO, audit_date, audit_equation, audit_identifiers, audit_numeric, check_date,
    decimal_number, identifier, missing, name_index, name_key, resolve_name, value,
)


DATE_FIELDS = {
    "Daily sales": ("Date",),
    "Catering invoices": ("Invoice date", "Event date", "Due date", "Received on"),
    "Aggregator payouts": ("Period from", "Period to", "Payout date"),
    "Vendors": ("Onboarded on",),
    "Purchase invoices": ("Invoice date", "Due date"),
    "Petty cash": ("Date",),
    "Cash-UPI variance": ("Date",),
    "Bank statement": ("Txn date", "Value date"),
}
OPTIONAL_DATES = {("Catering invoices", "Received on"), ("Vendors", "Onboarded on")}
NUMERIC_FIELDS = {
    "Outlets": ("Seats",),
    "Daily sales": ("Orders", "Gross sales", "Discounts", "Loyalty redeemed", "Net sales", "GST @5%", "Total billed", "Cash", "UPI", "Card", "Collected by aggregator / on credit", "Aggregator commission", "GST on commission", "Penalties"),
    "Catering invoices": ("Pax", "Rate per plate", "Gross", "Discount", "Net", "GST @5%", "Invoice total", "Credit days", "Amount received", "Balance"),
    "Aggregator payouts": ("Orders", "Net order value", "Commission", "GST on commission (18%)", "Penalties", "Ads / promotions", "TDS 194-O", "Payout expected", "Amount received", "Difference"),
    "Vendors": ("Credit days",),
    "Purchase invoices": ("Taxable value", "GST rate", "CGST", "SGST", "IGST", "Invoice total", "Amount paid", "Balance due"),
    "Vendor payables": ("Credit days", "No. of bills", "Invoiced", "Paid", "Outstanding", "Not yet due", "Overdue 1-30 days", "Overdue 31-60 days", "Overdue 61-90 days", "Overdue 90+ days"),
    "Petty cash": ("Amount",),
    "Cash-UPI variance": ("Cash as per POS", "UPI as per POS", "Cash counted at closing", "UPI as per payment app report", "Cash difference", "UPI difference", "Net difference"),
    "Bank accounts": ("Opening balance 1 Sep 2026",),
    "Bank statement": ("Withdrawal (Dr)", "Deposit (Cr)", "Balance"),
}
OPTIONAL_NUMBERS = {
    ("Outlets", "Seats"), ("Aggregator payouts", "Amount received"), ("Aggregator payouts", "Difference"),
    ("Bank accounts", "Opening balance 1 Sep 2026"), ("Bank statement", "Withdrawal (Dr)"),
    ("Bank statement", "Deposit (Cr)"),
}
SIGNED_NUMBERS = {"Balance", "Balance due", "Outstanding", "Difference", "Cash difference", "UPI difference", "Net difference"}
COUNTS = {"Seats", "Orders", "Pax", "Credit days", "No. of bills"}
ID_FIELDS = {
    "Outlets": ("Outlet code",), "Daily sales": ("Outlet code",),
    "Catering invoices": ("Invoice no",), "Aggregator payouts": ("Settlement ID", "Restaurant ID", "Aggregator"),
    "Vendors": ("Vendor ID",), "Purchase invoices": ("Vendor ID", "Vendor invoice no"),
    "Vendor payables": ("Vendor ID",), "Bank accounts": ("Account",), "Bank statement": ("Ref no",),
}


def audit_restaurant(workbook: dict[str, Sheet]) -> dict[str, Any]:
    from ledgerflow.ingestion.reconciliation import audit_reconciliation

    missing_sheets = RESTAURANT_LAYOUT.keys() - workbook.keys()
    if missing_sheets:
        raise ValueError(f"Missing configured worksheets: {', '.join(sorted(missing_sheets))}")
    layout = {name: sections(workbook[name], specs) for name, specs in RESTAURANT_LAYOUT.items()}
    tables = {name: items[0] for name, items in layout.items() if len(items) == 1}
    audit = Audit()
    _structure(audit, workbook, layout, tables)
    _relationships(audit, tables)
    _formulas(audit, tables)
    cutoff_kind, cutoff = check_date(workbook["Vendor payables"].rows[0].cell(2).effective_value)
    if cutoff_kind not in {"excel_date", "text_date"} or cutoff is None:
        raise ValueError("Vendor payables reporting date is missing, invalid, or ambiguous.")
    _contexts(audit, tables, cutoff)
    audit_reconciliation(audit, tables, layout["Summary"], cutoff)
    audit.metrics["reporting_date"] = cutoff.isoformat()
    audit.metrics["inventory"] = explore(workbook, RESTAURANT_LAYOUT)["worksheets"]
    return audit.result()


def _structure(audit: Audit, workbook: dict[str, Sheet], layout: dict, tables: dict[str, Section]) -> None:
    for name, blocks in layout.items():
        sheet = workbook[name]
        formula_errors = defaultdict(list)
        for row in sheet.rows:
            for cell in row.cells:
                if cell.kind == "f" and cell.cached is None:
                    formula_errors["formula_cache_missing"].append(row.number)
                if cell.kind == "e" or (cell.kind == "f" and cell.cached in {"#REF!", "#VALUE!", "#DIV/0!", "#N/A", "#NAME?", "#NUM!", "#NULL!"}):
                    formula_errors["excel_error_value"].append(row.number)
        for code, rows in formula_errors.items():
            audit.flag(code, name, (), rows)
        for block in blocks:
            audit_identifiers(audit, name, block)
            if block.summary_rows:
                audit.flag("summary_or_opening_row", name, (), (row.number for row in block.summary_rows), "intentional_structure", "info")
            signatures = defaultdict(list)
            for row in block.records:
                key = row_signature(row, len(block.headings))
                signatures[key].append(row.number)
            audit.flag("exact_duplicate_record", name, block.headings, (n for group in signatures.values() if len(group) > 1 for n in group))
    for name, headings in DATE_FIELDS.items():
        for heading in headings:
            audit_date(audit, name, tables[name], heading, optional=(name, heading) in OPTIONAL_DATES)
    for name, headings in NUMERIC_FIELDS.items():
        for heading in headings:
            audit_numeric(audit, name, tables[name], heading, optional=(name, heading) in OPTIONAL_NUMBERS,
                          signed=heading in SIGNED_NUMBERS, integer=heading in COUNTS,
                          upper=Decimal(1) if heading == "GST rate" else None)
    for name, headings in ID_FIELDS.items():
        table = tables[name]
        for heading in headings:
            audit.flag("missing_required_identifier", name, (heading,),
                       (row.number for row in table.records if missing(value(table, row, heading))), "confirmed_missing", "high")
            audit.flag("invalid_identifier_type", name, (heading,),
                       (row.number for row in table.records if not missing(value(table, row, heading)) and not isinstance(value(table, row, heading), str)),
                       "confirmed_format_error", "high")
    for name, heading in (("Vendors", "GSTIN"), ("Purchase invoices", "Vendor GSTIN")):
        table = tables[name]
        audit.flag("gstin_shape_invalid", name, (heading,), (row.number for row in table.records
                   if (item := value(table, row, heading)) is not None
                   and not re.fullmatch(r"\d{2}[a-z0-9]{13}", identifier(item) or "")))


def _relationships(audit: Audit, tables: dict[str, Section]) -> None:
    outlet, vendor = tables["Outlets"], tables["Vendors"]
    outlets = _master_groups(outlet, "Outlet code")
    vendors = _master_groups(vendor, "Vendor ID")
    outlet_index = name_index(outlet, "Outlet", "Outlet code")
    for name, column, display, target, master_label in (
        ("Daily sales", "Outlet code", "Outlet", outlets, "Outlet"),
        ("Purchase invoices", "Vendor ID", "Vendor name (as on bill)", vendors, "Vendor name"),
        ("Vendor payables", "Vendor ID", "Vendor name", vendors, "Vendor name"),
    ):
        table = tables[name]
        issues = defaultdict(list)
        for row in table.records:
            candidates = target.get(identifier(value(table, row, column)), [])
            if len(candidates) != 1:
                issues["ambiguous_master_key" if candidates else "unmatched_master_key"].append(row.number)
                continue
            canonical = candidates[0][master_label]
            observed = value(table, row, display)
            if observed != canonical:
                normalized = name_key(observed)
                rule = "display_name_format_variant" if normalized and normalized == name_key(canonical) else "display_name_differs_from_master"
                issues[rule].append(row.number)
            if name == "Purchase invoices":
                registered = identifier(candidates[0]["GSTIN"])
                invoiced = identifier(value(table, row, "Vendor GSTIN"))
                if registered and invoiced and registered != invoiced:
                    issues["vendor_tax_identifier_differs"].append(row.number)
        for code, rows in issues.items():
            columns = (column, "Vendor GSTIN") if code == "vendor_tax_identifier_differs" else (column, display)
            audit.flag(code, name, columns, rows)
    for name, heading in (("Catering invoices", "Billed by outlet"), ("Purchase invoices", "Bill to"),
                          ("Petty cash", "Outlet"), ("Cash-UPI variance", "Outlet")):
        table = tables[name]
        unresolved = defaultdict(list)
        for row in table.records:
            raw = value(table, row, heading)
            status, code = resolve_name(raw, outlet_index)
            if status != "matched":
                unresolved[f"location_{status}"].append(row.number)
            elif raw != outlets[code][0]["Outlet"]:
                unresolved["location_format_variant"].append(row.number)
        for code, rows in unresolved.items():
            audit.flag(code, name, (heading,), rows)
    payout = tables["Aggregator payouts"]
    platform_index = platform_outlets(outlet)
    for flag, multiple in (("unmapped_platform_restaurant_id", False), ("ambiguous_platform_restaurant_id", True)):
        audit.flag(flag, "Aggregator payouts", ("Aggregator", "Restaurant ID"),
                   (row.number for row in payout.records if
                    (len(platform_index.get(platform_key(payout, row), set())) > 1 if multiple
                     else not platform_index.get(platform_key(payout, row)))))


def _master_groups(section: Section, heading: str) -> dict:
    groups = defaultdict(list)
    for row in section.records:
        key = identifier(value(section, row, heading))
        if key:
            groups[key].append({field: value(section, row, field) for field in section.headings})
    return groups


def platform_key(section: Section, row: Row) -> tuple[str | None, str | None]:
    return identifier(value(section, row, "Aggregator")), identifier(value(section, row, "Restaurant ID"))


def platform_outlets(outlets: Section) -> dict[tuple[str, str], set[str]]:
    index = defaultdict(set)
    for row in outlets.records:
        code = identifier(value(outlets, row, "Outlet code"))
        for platform in ("Swiggy", "Zomato"):
            token = identifier(value(outlets, row, f"{platform} restaurant ID"))
            if token and code:
                index[platform.casefold(), token].add(code)
    return dict(index)


def _formulas(audit: Audit, tables: dict[str, Section]) -> None:
    sums = {
        "Daily sales": (("Net sales", (("Gross sales", 1), ("Discounts", -1), ("Loyalty redeemed", -1))),
                        ("Total billed", (("Net sales", 1), ("GST @5%", 1)))),
        "Catering invoices": (("Net", (("Gross", 1), ("Discount", -1))),
                              ("Invoice total", (("Net", 1), ("GST @5%", 1))),
                              ("Balance", (("Invoice total", 1), ("Amount received", -1)))),
        "Aggregator payouts": (("Payout expected", (("Net order value", 1), ("Commission", -1),
                               ("GST on commission (18%)", -1), ("Penalties", -1), ("Ads / promotions", -1), ("TDS 194-O", -1))),),
        "Purchase invoices": (("Invoice total", (("Taxable value", 1), ("CGST", 1), ("SGST", 1), ("IGST", 1))),
                              ("Balance due", (("Invoice total", 1), ("Amount paid", -1)))),
        "Vendor payables": (("Outstanding", (("Invoiced", 1), ("Paid", -1))),),
        "Cash-UPI variance": (("Cash difference", (("Cash counted at closing", 1), ("Cash as per POS", -1))),
                              ("UPI difference", (("UPI as per payment app report", 1), ("UPI as per POS", -1))),
                              ("Net difference", (("Cash difference", 1), ("UPI difference", 1)))),
    }
    for name, rules in sums.items():
        for target, terms in rules:
            audit_equation(audit, name, tables[name], target, terms)
    for name, basis in (("Daily sales", "Net sales"), ("Catering invoices", "Net")):
        audit_equation(audit, name, tables[name], "GST @5%", ((basis, Decimal(".05")),))
    audit_equation(audit, "Aggregator payouts", tables["Aggregator payouts"], "GST on commission (18%)",
                   (("Commission", Decimal(".18")),), classification="rounding_or_basis_difference", severity="low")
    cater = tables["Catering invoices"]
    audit_equation(audit, "Catering invoices", cater, "Gross", (), product=("Pax", "Rate per plate"))
    payout = tables["Aggregator payouts"]
    received = (row for row in payout.records if not missing(value(payout, row, "Amount received")))
    audit_equation(audit, "Aggregator payouts", payout, "Difference", (("Amount received", 1), ("Payout expected", -1)), only=received)
    pos = tables["Daily sales"]
    _balanced_fields(audit, "Daily sales", pos, "Total billed", ("Cash", "UPI", "Card", "Collected by aggregator / on credit"), "pos_tender_difference")
    _balanced_fields(audit, "Purchase invoices", tables["Purchase invoices"], None, ("CGST", "SGST", "IGST"), "purchase_tax_difference", product=("Taxable value", "GST rate"))
    _balanced_fields(audit, "Vendor payables", tables["Vendor payables"], "Outstanding", ("Not yet due", "Overdue 1-30 days", "Overdue 31-60 days", "Overdue 61-90 days", "Overdue 90+ days"), "aging_buckets_difference")


def _balanced_fields(audit: Audit, name: str, table: Section, target: str | None,
                     terms: tuple[str, ...], code: str, product: tuple[str, str] | None = None) -> None:
    differences = []
    for row in table.records:
        parts = [decimal_number(value(table, row, heading)) for heading in terms]
        if target:
            expected = decimal_number(value(table, row, target))
        else:
            left, right = (decimal_number(value(table, row, key)) for key in product)
            expected = left * right if left is not None and right is not None else None
        if expected is not None and all(part is not None for part in parts) and abs(expected - sum(parts, ZERO)) > CENT:
            differences.append(row.number)
    headings = (*terms, target) if target else (*terms, *product)
    audit.metrics.setdefault("balances_examined", {})[f"{name}.{code}"] = len(table.records)
    audit.flag(code, name, headings, differences, "confirmed_difference", "high")


def _contexts(audit: Audit, tables: dict[str, Section], cutoff: date) -> None:
    for name, first, last in (
        ("Catering invoices", "Invoice date", "Due date"),
        ("Catering invoices", "Invoice date", "Received on"),
        ("Purchase invoices", "Invoice date", "Due date"),
        ("Aggregator payouts", "Period to", "Payout date"),
    ):
        table = tables[name]
        reversed_dates = []
        for row in table.records:
            start = check_date(value(table, row, first))[1]
            end = check_date(value(table, row, last))[1]
            if start is not None and end is not None and end < start:
                reversed_dates.append(row.number)
        audit.flag("dates_out_of_business_order", name, (first, last), reversed_dates)
    for name, heading in (("Catering invoices", "Invoice date"), ("Aggregator payouts", "Payout date")):
        table = tables[name]
        audit.flag("record_dated_after_cutoff", name, (heading,),
                   (row.number for row in table.records if (day := check_date(value(table, row, heading))[1]) and day > cutoff),
                   "reporting_scope_exception", "medium")
    for name, status, amount, reference in (
        ("Purchase invoices", "Payment status", "Amount paid", "Payment ref"),
        ("Aggregator payouts", "Status", "Amount received", "UTR"),
        ("Catering invoices", "Status", "Amount received", "Received on"),
    ):
        table = tables[name]
        by_status = Counter()
        absent = defaultdict(list)
        for row in table.records:
            if missing(value(table, row, reference)):
                by_status[str(value(table, row, status))] += 1
                paid = decimal_number(value(table, row, amount))
                absent["payment_evidence_missing" if paid and paid > 0 else "payment_evidence_absent_without_receipt"].append(row.number)
        audit.metrics.setdefault("missing_payment_evidence_by_status", {})[name] = dict(by_status)
        audit.flag("payment_evidence_missing", name, (amount, reference), absent["payment_evidence_missing"], "potential_anomaly", "high")
        audit.flag("payment_evidence_absent_without_receipt", name, (amount, reference), absent["payment_evidence_absent_without_receipt"], "intentional_missing", "info")
    for name, heading, evidence in (("Petty cash", "Paid to", "Bill available"), ("Cash-UPI variance", "Cashier remarks", None)):
        table = tables[name]
        audit.flag("optional_context_missing", name, tuple(field for field in (heading, evidence) if field),
                   (row.number for row in table.records if missing(value(table, row, heading))), "context_dependent", "low")
    petty = tables["Petty cash"]
    audit.flag("petty_cash_no_supporting_bill", "Petty cash", ("Bill available",),
               (row.number for row in petty.records if identifier(value(petty, row, "Bill available")) == "no"), "documentation_gap", "low")
    variance = tables["Cash-UPI variance"]
    signed_fields = ("Cash difference", "UPI difference", "Net difference")
    audit.metrics["signed_variance_counts"] = {
        heading: sum((decimal_number(value(variance, row, heading)) or ZERO) < ZERO for row in variance.records)
        for heading in signed_fields
    }
    audit.metrics["offsetting_tender_differences"] = sum(
        decimal_number(value(variance, row, "Net difference")) == ZERO
        and (decimal_number(value(variance, row, "Cash difference")) or ZERO) != ZERO
        for row in variance.records
    )
    payout = tables["Aggregator payouts"]
    status_counts = Counter()
    contradictory = []
    for row in payout.records:
        status = identifier(value(payout, row, "Status"))
        amount = decimal_number(value(payout, row, "Amount received"))
        difference = decimal_number(value(payout, row, "Difference"))
        status_counts[status or "missing"] += 1
        if (status == "short received" and (amount is None or difference is None or difference >= -CENT)
            or status == "reconciled" and (amount is None or difference is None or abs(difference) > CENT)
            or status in {"pending - not yet due", "not received"} and amount is not None):
            contradictory.append(row.number)
    audit.metrics["payout_source_status_counts"] = dict(status_counts)
    audit.flag("payout_status_amount_conflict", "Aggregator payouts", ("Status", "Amount received", "Difference"), contradictory)
