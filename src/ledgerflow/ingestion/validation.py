"""Pre-ingestion checks and conservative bank allocation of normalized records."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
import json
from typing import Iterable
from uuid import UUID

from openpyxl.utils import column_index_from_string, get_column_letter

from ledgerflow.ingestion.normalization_profile import MONEY_FIELDS, TABLES
from ledgerflow.ingestion.normalize import PreparedWorkbook, Record
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import ZERO, decimal_number, identifier
from ledgerflow.ingestion.reconciliation import bank_narration_tokens


class ValidationError(ValueError):
    """Normalization failed a structural or source-preservation invariant."""


@dataclass(frozen=True)
class ValidatedWorkbook:
    prepared: PreparedWorkbook
    allocations: tuple[Record, ...]
    additional_issues: tuple[Record, ...]
    financial_cells_checked: int

    def rows(self, table: str) -> list[Record]:
        if table == "recon_bank_allocation":
            return list(self.allocations)
        if table == "audit_data_issue":
            return [*self.prepared.rows(table), *self.additional_issues]
        return self.prepared.rows(table)


def validate_workbook(book: PreparedWorkbook) -> ValidatedWorkbook:
    registry, payloads = _source_inventory(book)
    _verify_dimensions_and_links(book, registry)
    comparisons = _verify_source_values(book, registry, payloads)
    allocations, issues = propose_verified_allocations(book)
    _verify_allocations(book, allocations)
    return ValidatedWorkbook(book, tuple(allocations), tuple(issues), comparisons)


def _source_inventory(book: PreparedWorkbook) -> tuple[dict[UUID, Record], dict[UUID, dict]]:
    sources = book.rows("raw_source_row")
    registry = {row["source_row_id"]: row for row in sources}
    coordinates = {(row["sheet_name"], row["excel_row"]): row["source_row_id"] for row in sources}
    if len(sources) != len(registry) or len(sources) != len(coordinates) or coordinates != book.source_ids:
        raise ValidationError("Raw source coordinates and identities must be complete and unique.")
    if len(book.rows("raw_workbook")) != 1 or book.rows("raw_workbook")[0]["sha256"] != book.digest:
        raise ValidationError("Workbook checksum metadata is missing or inconsistent.")
    sheet_names = {row["sheet_name"] for row in book.rows("raw_worksheet")}
    if not RESTAURANT_LAYOUT.keys() <= sheet_names or any(name not in sheet_names for name, _ in coordinates):
        raise ValidationError("The raw worksheet inventory does not cover all source coordinates.")
    payloads = {source: json.loads(row["cells"], parse_float=Decimal) for source, row in registry.items()}
    return registry, payloads


def _verify_dimensions_and_links(book: PreparedWorkbook, registry: dict[UUID, Record]) -> None:
    for table, records in book.tables.items():
        for row in records:
            if row["workbook_id"] != book.workbook_id:
                raise ValidationError(f"Workbook scope drift in {table}.")
            if "source_row_id" in row and row["source_row_id"] not in registry:
                raise ValidationError(f"Untraceable source row in {table}.")
    targets = {name: {row[key] for row in book.rows(table)} for name, (table, key) in {
        "location_id": ("dim_location", "location_id"), "vendor_id": ("dim_vendor", "vendor_id"),
        "account_id": ("dim_account", "account_id"), "platform_outlet_id": ("dim_platform_outlet", "platform_outlet_id"),
    }.items()}
    for table, records in book.tables.items():
        if not table.startswith("fact_") and table not in {"dim_location_alias", "dim_platform_outlet"}:
            continue
        for row in records:
            for key in row.keys() & targets.keys():
                if row[key] is not None and row[key] not in targets[key]:
                    raise ValidationError(f"Untraceable dimension link in {table}.{key}.")


def _raw_value(cell: dict) -> object:
    return cell.get("cached") if cell.get("type") == "f" else cell.get("value")


def _verify_source_values(book: PreparedWorkbook, registry: dict[UUID, Record], payloads: dict[UUID, dict]) -> int:
    raw_only = {row["source_row_id"] for row in book.rows("audit_data_issue") if row["issue_code"].startswith("raw_only_")}
    invalid_amount = {(row["source_row_id"], row["source_column"]) for row in book.rows("audit_data_issue")
                      if row["issue_code"] == "invalid_or_unrepresentable_amount"}
    comparisons = 0
    for spec in TABLES:
        header_row = RESTAURANT_LAYOUT[spec.sheet][0].header
        header = payloads[book.source_ids[spec.sheet, header_row]]
        columns = {_raw_value(cell): address for address, cell in header.items()}
        records = book.rows(spec.table)
        used = {row["source_row_id"] for row in records}
        expected = {key for key, row in registry.items() if row["sheet_name"] == spec.sheet and row["row_role"] == "detail"}
        if spec.table.startswith("fact_") and (len(records) != len(used) or used != expected - raw_only):
            raise ValidationError(f"Missing, duplicated, or unaccounted transaction records in {spec.table}.")
        for row in records:
            source = row["source_row_id"]
            if spec.table == "dim_location" and row["location_type"] == "staff_canteen" and registry[source]["sheet_name"] == "Summary":
                continue
            if registry[source]["sheet_name"] != spec.sheet:
                raise ValidationError(f"Wrong worksheet provenance in {spec.table}.")
            for field in spec.fields.keys() & (MONEY_FIELDS | {"gst_rate"}):
                address = columns[spec.fields[field]]
                cell = payloads[source].get(address, {})
                raw = decimal_number(_raw_value(cell), allow_text=True)
                excused = row[field] is None and (source, column_index_from_string(address)) in invalid_amount
                if raw != row[field] and not excused:
                    raise ValidationError(f"A typed amount differs from its Excel cell in {spec.table}.{field}.")
                if row[field] is not None:
                    comparisons += 1
    for row in book.rows("control_reported_metric"):
        cell = payloads[row["source_row_id"]].get(get_column_letter(row["source_column"]), {})
        if decimal_number(_raw_value(cell), allow_text=True) != row["reported_value"]:
            raise ValidationError("A reported control differs from its Excel source cell.")
        comparisons += 1
    return comparisons


def _groups(rows: Iterable[Record], key: str) -> dict[str, list[Record]]:
    groups = defaultdict(list)
    for row in rows:
        token = identifier(row[key])
        if token:
            groups[token].append(row)
    return dict(groups)


def propose_verified_allocations(book: PreparedWorkbook) -> tuple[list[Record], list[Record]]:
    allocations = []
    review = PreparedWorkbook(book.workbook_id, book.digest, book.reporting_date)
    bank_rows = book.rows("fact_bank_transaction")
    credits = defaultdict(dict)
    for row in bank_rows:
        if not row["deposit"] or row["deposit"] <= ZERO:
            continue
        tokens = bank_narration_tokens(row["narration"] or "")
        token = identifier(row["bank_reference"])
        if token:
            tokens.add(token)
        for token in tokens:
            credits[token][row["bank_transaction_id"]] = row
    proposed_credits = defaultdict(list)
    for reference, payouts in _groups(book.rows("fact_aggregator_payout"), "utr").items():
        candidates = credits[reference]
        if len(payouts) != 1 or len(candidates) != 1:
            _flag_group(review, payouts, "payout_allocation_not_unique", "Payout reference does not identify one receipt and one bank credit.")
            continue
        payout = payouts[0]
        credit = next(iter(candidates.values()))
        amount = payout["amount_received"]
        if amount != credit["deposit"] or payout["reported_payout_date"] not in {credit["transaction_date"], credit["value_date"]}:
            _flag_group(review, payouts, "payout_allocation_evidence_differs", "Reference matched, but exact amount and a known date are required.")
            continue
        if payout["reported_payout_date"] is None:
            _flag_group(review, payouts, "payout_allocation_date_missing", "The receipt date is unavailable.")
            continue
        proposed_credits[credit["bank_transaction_id"]].append((payout, credit, amount))
    for candidates in proposed_credits.values():
        if len(candidates) != 1:
            _flag_group(review, [payout for payout, _, _ in candidates], "payout_credit_claimed_twice", "Multiple payout references claim the same bank credit.")
            continue
        payout, credit, amount = candidates[0]
        allocations.append(_allocation(book, credit, amount, "exact_payout_reference_amount_date", payout=payout["payout_id"]))

    debits = _groups((row for row in bank_rows if row["withdrawal"] and row["withdrawal"] > ZERO), "bank_reference")
    audited_differences = {row["source_row_id"] for row in book.rows("audit_data_issue")
                           if row["issue_code"] == "vendor_payment_group_amount_difference"}
    for reference, invoices in _groups(book.rows("fact_purchase_invoice"), "payment_ref").items():
        candidates = debits.get(reference, [])
        amounts = [invoice["amount_paid"] for invoice in invoices]
        if len(candidates) != 1 or any(amount is None or amount <= ZERO for amount in amounts):
            _flag_group(review, invoices, "vendor_allocation_inputs_incomplete", "A unique bank debit and positive reported paid amounts are required.")
            continue
        debit = candidates[0]
        if sum(amounts, ZERO) != debit["withdrawal"]:
            unseen = [invoice for invoice in invoices if invoice["source_row_id"] not in audited_differences]
            _flag_group(review, unseen, "vendor_allocation_amount_differs", "Grouped recorded amounts do not exactly match the bank debit.")
            continue
        if any(invoice["invoice_date"] and invoice["invoice_date"] > debit["transaction_date"] for invoice in invoices):
            _flag_group(review, invoices, "vendor_debit_precedes_invoice", "Payment may be an advance or have a date discrepancy. Allocation requires review.")
            continue
        for invoice, amount in zip(invoices, amounts, strict=True):
            allocations.append(_allocation(book, debit, amount, "exact_vendor_reference_group_amount", invoice=invoice["purchase_invoice_id"]))
    return allocations, review.rows("audit_data_issue")


def _flag_group(book: PreparedWorkbook, rows: list[Record], code: str, explanation: str) -> None:
    for row in rows:
        book.issue(row["source_row_id"], code, explanation, classification="reconciliation_review")


def _allocation(book: PreparedWorkbook, movement: Record, amount: Decimal, method: str, *, payout: UUID | None = None,
                invoice: UUID | None = None) -> Record:
    return {"workbook_id": book.workbook_id, "bank_transaction_id": movement["bank_transaction_id"], "payout_id": payout,
            "purchase_invoice_id": invoice, "allocated_amount": amount, "match_method": method}


def _verify_allocations(book: PreparedWorkbook, allocations: list[Record]) -> None:
    bank = {row["bank_transaction_id"]: row for row in book.rows("fact_bank_transaction")}
    totals = defaultdict(Decimal)
    identities = set()
    for row in allocations:
        key = row["bank_transaction_id"], row["payout_id"], row["purchase_invoice_id"]
        bank_key, payout, invoice = key
        if (payout is None) == (invoice is None) or key in identities or row["allocated_amount"] <= ZERO:
            raise ValidationError("An allocation must identify one positive, unique movement-document pair.")
        identities.add(key)
        transaction = bank.get(bank_key)
        direction = "deposit" if payout is not None else "withdrawal"
        if transaction is None or transaction[direction] is None:
            raise ValidationError("An allocation has no corresponding bank movement of the expected direction.")
        totals[bank_key, direction] += row["allocated_amount"]
    if any(amount != bank[key][direction] for (key, direction), amount in totals.items()):
        raise ValidationError("Verified allocations do not sum exactly to their bank movements.")
