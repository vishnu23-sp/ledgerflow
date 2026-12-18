"""Prepare separate raw and typed records from a restaurant workbook."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any
from uuid import UUID, NAMESPACE_URL, uuid5

from openpyxl.utils import get_column_letter

from ledgerflow.ingestion.explore import Row, Section, Sheet, read_workbook, sections
from ledgerflow.ingestion.normalization_profile import COUNT_FIELDS, DATE_FIELDS, MONEY_FIELDS, NATURAL_KEYS, TABLES, TableSpec
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import check_date, decimal_number, identifier, missing, name_key, resolve_name, value
from ledgerflow.ingestion.restaurant_checks import audit_restaurant


Record = dict[str, Any]
MONEY_UNIT = Decimal("0.0001")
RATE_UNIT = Decimal("0.000001")


@dataclass
class PreparedWorkbook:
    workbook_id: UUID
    digest: str
    reporting_date: date
    tables: dict[str, list[Record]] = field(default_factory=lambda: defaultdict(list))
    source_ids: dict[tuple[str, int], UUID] = field(default_factory=dict)

    def rows(self, table: str) -> list[Record]:
        return self.tables.get(table, [])

    def add(self, table: str, **fields: Any) -> None:
        self.tables[table].append({"workbook_id": self.workbook_id, **fields})

    def issue(self, source: UUID, code: str, explanation: str, *, column: int | None = None,
              severity: str = "high", classification: str = "normalization_review", status: str = "open",
              resolution: str | None = None, rule: str = "") -> None:
        issue_key = json.dumps((str(source), code, column, rule), separators=(",", ":"))
        self.add("audit_data_issue", source_row_id=source, source_column=column, issue_key=issue_key,
                 issue_code=code, classification=classification, severity=severity, status=status,
                 explanation=explanation, resolution_note=resolution)


def prepare_workbook(path: Path, *, currency_code: str = "INR") -> PreparedWorkbook:
    """Read, hash, and normalize one immutable byte snapshot without database writes."""
    blob = path.read_bytes()
    digest = sha256(blob).hexdigest()
    return normalize_workbook(read_workbook(blob), digest=digest, filename=path.name, currency_code=currency_code)


def normalize_workbook(sheets: dict[str, Sheet], *, digest: str, filename: str,
                       currency_code: str = "INR") -> PreparedWorkbook:
    from ledgerflow.ingestion.controls import add_controls

    absent = RESTAURANT_LAYOUT.keys() - sheets.keys()
    if absent:
        raise ValueError(f"Missing configured worksheets: {', '.join(sorted(absent))}")
    cutoff = check_date(sheets["Vendor payables"].rows[0].cell(2).effective_value)[1] if sheets["Vendor payables"].rows else None
    if cutoff is None:
        raise ValueError("Vendor payables reporting date is missing, invalid, or ambiguous.")
    book = PreparedWorkbook(uuid5(NAMESPACE_URL, f"ledgerflow:sha256:{digest}"), digest, cutoff)
    book.add("raw_workbook", file_name=filename, sha256=digest, currency_code=currency_code, reporting_date=cutoff)
    layout = {name: sections(sheet, RESTAURANT_LAYOUT.get(name)) for name, sheet in sheets.items()}
    _capture_raw(book, sheets, layout)
    for spec in TABLES:
        section, = layout[spec.sheet]
        _map_table(book, spec, section)
        if spec.table.startswith("dim_"):
            _quarantine_duplicate_keys(book, spec.table)
    accepted_aliases = _link_records(book, sheets, layout)
    for spec in TABLES:
        if spec.table.startswith("fact_"):
            _quarantine_duplicate_keys(book, spec.table)
    add_controls(book, layout)
    _copy_audit(book, audit_restaurant(sheets)["findings"], layout, accepted_aliases)
    return book


def _json_value(raw: Any) -> Any:
    if isinstance(raw, (date, datetime, time)):
        return raw.isoformat()
    if isinstance(raw, timedelta):
        return {"days": raw.days, "seconds": raw.seconds, "microseconds": raw.microseconds}
    if isinstance(raw, Decimal):
        return str(raw)
    if hasattr(raw, "__dict__"):
        return {key: _json_value(item) for key, item in vars(raw).items()}
    return raw


def _capture_raw(book: PreparedWorkbook, sheets: dict[str, Sheet], layout: dict[str, tuple[Section, ...]]) -> None:
    for position, (name, sheet) in enumerate(sheets.items(), 1):
        book.add("raw_worksheet", sheet_name=name, sheet_position=position)
        roles = {}
        for block in layout[name]:
            roles[block.spec.header] = "header"
            role = "control" if name in {"Summary", "Vendor payables", "Bank accounts"} else "detail"
            roles.update((row.number, role) for row in block.records)
            roles.update((row.number, "control") for row in block.summary_rows)
        default_role = "metadata" if name in {"Readme", "Summary", "Vendor payables"} else "unclassified"
        for row in sheet.rows:
            source = uuid5(book.workbook_id, json.dumps((name, row.number)))
            book.source_ids[name, row.number] = source
            payload = {}
            for column, cell in enumerate(row.cells, 1):
                if cell.value is None:
                    continue
                entry = {"type": cell.kind, "number_format": cell.number_format}
                if cell.kind == "f":
                    entry.update(formula=_json_value(cell.value), cached=_json_value(cell.cached))
                else:
                    entry["value"] = _json_value(cell.value)
                payload[get_column_letter(column)] = entry
            book.add("raw_source_row", source_row_id=source, sheet_name=name, excel_row=row.number,
                     row_role=roles.get(row.number, default_role if row.populated else "blank"),
                     cells=json.dumps(payload, ensure_ascii=False, allow_nan=False))


def fixed_decimal(raw: Any, unit: Decimal = MONEY_UNIT) -> Decimal | None:
    """Accept a finite value only when the target decimal can store it exactly."""
    number = decimal_number(raw, allow_text=True)
    if number is None:
        return None
    try:
        stored = number.quantize(unit)
    except InvalidOperation:
        return None
    limit = Decimal("1000") if unit == RATE_UNIT else Decimal("10000000000000000")
    return stored if stored == number and abs(stored) < limit else None


def _convert(target: str, raw: Any, cutoff: date) -> tuple[Any, str | None]:
    if missing(raw):
        return None, None
    if target in DATE_FIELDS:
        kind, parsed = check_date(raw)
        if kind == "ambiguous":
            return None, "ambiguous_date"
        if parsed and isinstance(raw, str) and re.fullmatch(r"\d{1,2}([/.-])\d{1,2}\1\d{2}", raw.strip()):
            if abs(parsed.year - cutoff.year) > 1:
                return None, "unverified_two_digit_year"
        return (parsed, None) if parsed else (None, "invalid_date")
    if target in MONEY_FIELDS or target == "gst_rate":
        unit = RATE_UNIT if target == "gst_rate" else MONEY_UNIT
        amount = fixed_decimal(raw, unit)
        if amount is None or (target == "gst_rate" and not 0 <= amount <= 1):
            return None, "invalid_or_unrepresentable_amount"
        return amount, None
    if target in COUNT_FIELDS:
        number = decimal_number(raw, allow_text=True)
        if number is None or number != number.to_integral_value() or not 0 <= number < 2**31:
            return None, "invalid_count"
        return int(number), None
    if target == "bill_available":
        if isinstance(raw, bool):
            return raw, None
        flag = {"yes": True, "no": False}.get(identifier(raw))
        return (flag, None) if flag is not None else (None, "invalid_yes_no")
    return (raw.strip(), None) if isinstance(raw, str) else (None, "expected_text")


def _map_table(book: PreparedWorkbook, spec: TableSpec, section: Section) -> None:
    columns = {heading: column for column, heading in enumerate(section.headings, 1)}
    absent = set(spec.fields.values()) - columns.keys()
    if absent:
        raise ValueError(f"Missing headers in {spec.sheet}: {', '.join(sorted(absent))}")
    for row in section.records:
        source = book.source_ids[spec.sheet, row.number]
        entry = {spec.key: uuid5(source, spec.table), "source_row_id": source}
        for target, heading in spec.fields.items():
            column = columns[heading]
            converted, problem = _convert(target, row.cell(column).effective_value, book.reporting_date)
            entry[target] = converted
            if problem and problem not in {"ambiguous_date", "invalid_date"}:
                book.issue(source, problem, f"{heading} could not be represented safely.", column=column)
        unusable = sorted(key for key in spec.required if entry[key] is None)
        if spec.table == "fact_aggregator_payout" and not unusable and entry["period_end"] < entry["period_start"]:
            unusable.append("period_end")
        if spec.table == "fact_bank_transaction":
            raw_direction = tuple(row.cell(columns[heading]).effective_value for heading in ("Withdrawal (Dr)", "Deposit (Cr)"))
            amounts = (entry["withdrawal"], entry["deposit"])
            if sum(not missing(item) for item in raw_direction) != 1 or sum(item is not None and item > 0 for item in amounts) != 1:
                unusable.append("bank transaction direction")
        if unusable:
            book.issue(source, "raw_only_required_fields", f"No normalized row because these fields need review: {', '.join(unusable)}.")
        else:
            book.add(spec.table, **entry)


def _lookup(records: list[Record], label: str, key: str) -> dict[str, set[UUID]]:
    index = defaultdict(set)
    for item in records:
        token = identifier(item[label])
        if token:
            index[token].add(item[key])
    return dict(index)


def _one(matches: set[UUID] | None) -> UUID | None:
    return next(iter(matches)) if matches is not None and len(matches) == 1 else None


def _quarantine_duplicate_keys(book: PreparedWorkbook, table: str) -> None:
    fields = NATURAL_KEYS.get(table)
    if fields is None:
        return
    grouped = defaultdict(list)
    for entry in book.rows(table):
        key = tuple(identifier(entry[name]) if isinstance(entry[name], str) else entry[name] for name in fields)
        if None not in key:
            grouped[key].append(entry["source_row_id"])
    duplicates = {source for rows in grouped.values() if len(rows) > 1 for source in rows}
    for source in sorted(duplicates):
        book.issue(source, "raw_only_duplicate_business_key", f"Every row for this duplicate {table} identity needs review.")
    if duplicates:
        book.tables[table] = [entry for entry in book.rows(table) if entry["source_row_id"] not in duplicates]


def _link_records(book: PreparedWorkbook, sheets: dict[str, Sheet], layout: dict[str, tuple[Section, ...]]) -> set[UUID]:
    locations = book.rows("dim_location")
    for location in locations:
        location["location_type"] = "central_kitchen" if name_key(location["location_name"]) == "central kitchen" else "outlet"
    aliases = _supported_purchase_aliases(book, sheets, layout)
    by_code = _lookup(locations, "outlet_code", "location_id")
    by_name = defaultdict(set)
    for location in locations:
        by_name[name_key(location["location_name"])].add(location["location_id"])
    outlet_types = layout["Outlets"][0]
    for row in outlet_types.records:
        source = book.source_ids["Outlets", row.number]
        code = _one(by_code.get(identifier(value(outlet_types, row, "Outlet code"))))
        for platform in ("Swiggy", "Zomato"):
            external_id = value(outlet_types, row, f"{platform} restaurant ID")
            if code and identifier(external_id):
                book.add("dim_platform_outlet", platform_outlet_id=uuid5(source, platform), source_row_id=source,
                         location_id=code, platform=platform, restaurant_id=external_id.strip())
    _quarantine_duplicate_keys(book, "dim_platform_outlet")
    platforms = {(identifier(entry["platform"]), identifier(entry["restaurant_id"])): entry["platform_outlet_id"]
                 for entry in book.rows("dim_platform_outlet")}
    vendors = _lookup(book.rows("dim_vendor"), "vendor_code", "vendor_id")
    accounts = {entry["account_id"] for entry in book.rows("dim_account") if identifier(entry["account_type"]) == "current account"}
    bank_account = _one(accounts)
    accepted = set()
    for table, label in (("fact_catering_invoice", "source_location_label"), ("fact_purchase_invoice", "source_bill_to"),
                         ("fact_petty_cash", "source_location_label"), ("fact_cash_upi_variance", "source_location_label")):
        for entry in book.rows(table):
            location_key = name_key(entry[label])
            _, resolved = resolve_name(entry[label], by_name)
            alias = aliases.get(location_key) if table == "fact_purchase_invoice" else None
            entry["location_id"] = alias if alias and resolved is None else resolved
            if alias and resolved is None:
                accepted.add(entry["source_row_id"])
            if table == "fact_purchase_invoice":
                entry["vendor_id"] = _one(vendors.get(identifier(entry["source_vendor_code"])))
    for entry in book.rows("fact_daily_sale"):
        entry["location_id"] = _one(by_code.get(identifier(entry["source_outlet_code"])))
    for entry in book.rows("fact_aggregator_payout"):
        entry["platform_outlet_id"] = platforms.get((identifier(entry["source_platform"]), identifier(entry["source_restaurant_id"])))
    for entry in book.rows("fact_bank_transaction"):
        entry["account_id"] = bank_account
        if bank_account is None:
            book.issue(entry["source_row_id"], "raw_only_bank_account_unresolved", "Current-account statement could not be assigned uniquely.")
    if bank_account is None:
        book.tables["fact_bank_transaction"] = []
    return accepted


def _supported_purchase_aliases(book: PreparedWorkbook, sheets: dict[str, Sheet],
                                layout: dict[str, tuple[Section, ...]]) -> dict[str, UUID]:
    """Apply two independently supported, purchase-scoped labels for this export family."""
    aliases = {}
    purchase = layout["Purchase invoices"][0]
    labels = {name_key(value(purchase, row, "Bill to")) for row in purchase.records}
    outlet = layout["Outlets"][0]
    central = [row for row in outlet.records if name_key(value(outlet, row, "Outlet")) == "central kitchen"
               and "bommasandra" in (name_key(value(outlet, row, "Address")) or "").split()]
    locations = book.rows("dim_location")
    if len(central) == 1:
        source = book.source_ids["Outlets", central[0].number]
        match = [entry for entry in locations if entry["source_row_id"] == source]
        if len(match) == 1:
            _add_alias(book, aliases, labels, "Central Kitchen - Bommasandra", match[0],
                       "Outlets identifies Central Kitchen and its Bommasandra address.")
    canteen = "Staff Canteen (CK)"
    claims = [row for block in layout["Summary"] if block.spec.name == "purchases by location"
              for row in block.records if name_key(value(block, row, "Bill to")) == name_key(canteen)]
    named_in_guide = any("staff canteen" in (name_key(cell.value) or "") for row in sheets["Readme"].rows for cell in row.cells)
    if len(claims) == 1 and named_in_guide and name_key(canteen) in labels:
        source = book.source_ids["Summary", claims[0].number]
        location = {"location_id": uuid5(source, "dim_location"), "source_row_id": source, "outlet_code": None,
                    "location_name": "Staff Canteen", "location_type": "staff_canteen", "format": None, "seats": None,
                    "upi_merchant_id": None, "card_merchant_id": None}
        if not any(name_key(entry["location_name"]) == "staff canteen" for entry in locations):
            book.add("dim_location", **location)
            _add_alias(book, aliases, labels, canteen, location, "Readme and the purchase Summary identify the canteen separately.")
    return aliases


def _add_alias(book: PreparedWorkbook, aliases: dict[str, UUID], labels: set, label: str, location: Record, note: str) -> None:
    key = name_key(label)
    if key in labels:
        aliases[key] = location["location_id"]
        book.add("dim_location_alias", location_id=location["location_id"], source_row_id=location["source_row_id"],
                 source_scope="Purchase invoices.Bill to", alias_key=key, alias_label=label, review_note=note)


def _copy_audit(book: PreparedWorkbook, findings: list[dict], layout: dict[str, tuple[Section, ...]],
                accepted_aliases: set[UUID]) -> None:
    for item in findings:
        name, headings = item["worksheet"], item["columns"]
        columns = {block.headings.index(headings[0]) + 1 for block in layout[name] if len(headings) == 1 and headings[0] in block.headings}
        column = next(iter(columns)) if len(columns) == 1 else None
        for row in item["source_rows"]:
            source = book.source_ids[name, row]
            status, resolution = "open", None
            if item["classification"] in {"intentional_structure", "intentional_missing", "valid_relationship_candidate"}:
                status, resolution = "accepted_exception", "Source context identifies an expected condition."
            if source in accepted_aliases and item["code"] == "location_unmatched":
                status, resolution = "resolved", "Workbook evidence supports a purchase-scoped location alias."
            book.issue(source, item["code"], f"Workbook audit identified {item['code'].replace('_', ' ')}.",
                       column=column, rule="|".join(headings), severity=item["severity"], classification=item["classification"],
                       status=status, resolution=resolution)
