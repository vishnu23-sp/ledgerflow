"""Deterministic evidence rules for the five Phase 1 remediation groups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
import re
from typing import Iterable

from ledgerflow.ingestion.explore import Row, Section, Sheet, sections
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import CENT, ZERO, check_date, decimal_number, identifier, name_key, numeric_date_candidates, value
from ledgerflow.ingestion.restaurant_checks import platform_key, platform_outlets


PURCHASE = "Purchase invoices"
VENDORS = "Vendors"
PAYABLES = "Vendor payables"
OUTLETS = "Outlets"
PETTY = "Petty cash"
VARIANCE = "Cash-UPI variance"
SALES = "Daily sales"
BANK = "Bank statement"
PAYOUTS = "Aggregator payouts"

GROUPS = {
    "ambiguous_invoice_dates": ("ambiguous_date", {PURCHASE}),
    "unmatched_locations": ("location_unmatched", {PETTY, VARIANCE}),
    "missing_vendor_references": ("payment_evidence_missing", {PURCHASE}),
    "vendor_payment_discrepancies": ("vendor_payment_group_amount_difference", {PURCHASE}),
    "commission_tax_rounding": ("calculation_mismatch", {PAYOUTS}),
}
REVIEW_VERSION = "task-1.10-v1"
STATUS = {"resolved": "resolved", "partially_resolved": "open", "unresolved": "open",
          "valid_business_exception": "accepted_exception"}


@dataclass(frozen=True)
class Evidence:
    worksheet: str
    row: int
    role: str


@dataclass(frozen=True)
class Decision:
    group: str
    worksheet: str
    row: int
    disposition: str
    method: str
    explanation: str
    evidence: tuple[Evidence, ...] = ()

    @property
    def issue_code(self) -> str:
        return GROUPS[self.group][0]

    @property
    def status(self) -> str:
        return STATUS[self.disposition]

    def note(self) -> str:
        return json.dumps({"review": REVIEW_VERSION, **asdict(self)}, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class LocationChange:
    master_row: int
    alias_label: str
    method: str


@dataclass
class RemediationPlan:
    review: list[Decision] = field(default_factory=list)
    dates: dict[int, date] = field(default_factory=dict)
    locations: dict[tuple[str, int], LocationChange] = field(default_factory=dict)
    payment_references: dict[int, int] = field(default_factory=dict)


def plan_remediation(workbook: dict[str, Sheet], findings: list[dict]) -> RemediationPlan:
    tables = {sheet: sections(workbook[sheet], specs)[0]
              for sheet, specs in RESTAURANT_LAYOUT.items() if len(specs) == 1}
    targets = {group: sorted({(finding["worksheet"], row) for finding in findings
                              if finding["code"] == code and finding["worksheet"] in sheets
                              and (group != "commission_tax_rounding" or finding["columns"][0] == "GST on commission (18%)")
                              for row in finding["source_rows"]})
               for group, (code, sheets) in GROUPS.items()}
    result = RemediationPlan()
    _dates(result, tables, {row for _, row in targets["ambiguous_invoice_dates"]})
    _locations(result, tables, targets["unmatched_locations"])
    _payments(result, tables, {row for _, row in targets["missing_vendor_references"]},
              {row for _, row in targets["vendor_payment_discrepancies"]})
    _tax_rounding(result, tables, {row for _, row in targets["commission_tax_rounding"]})
    return result


def _decide(plan: RemediationPlan, group: str, sheet: str, number: int, disposition: str,
            method: str, explanation: str, evidence: Iterable[Evidence] = ()) -> None:
    plan.review.append(Decision(group, sheet, number, disposition, method, explanation, tuple(evidence)))


def _groups(table: Section, heading: str) -> dict[str, list[Row]]:
    groups = defaultdict(list)
    for row in table.records:
        key = identifier(value(table, row, heading))
        if key:
            groups[key].append(row)
    return dict(groups)


def _num(table: Section, row: Row, heading: str) -> Decimal | None:
    return decimal_number(value(table, row, heading))


def _day(table: Section, row: Row, heading: str) -> date | None:
    return check_date(value(table, row, heading))[1]


def _dates(plan: RemediationPlan, tables: dict[str, Section], targets: set[int]) -> None:
    purchases, vendors, payables = (tables[name] for name in (PURCHASE, VENDORS, PAYABLES))
    p_groups, v_groups, a_groups = (_groups(table, "Vendor ID") for table in (purchases, vendors, payables))
    for row in purchases.records:
        if row.number not in targets:
            continue
        key = identifier(value(purchases, row, "Vendor ID"))
        due = _day(purchases, row, "Due date")
        possible = numeric_date_candidates(value(purchases, row, "Invoice date"))
        vendor, aging = v_groups.get(key, []), a_groups.get(key, [])
        support = [(peer.number, _day(purchases, peer, "Invoice date"), _day(purchases, peer, "Due date"))
                   for peer in p_groups.get(key, []) if peer.number not in targets]
        support = [(number, invoice, end) for number, invoice, end in support if invoice is not None and end is not None]
        evidence = [Evidence(VENDORS, item.number, "supplier credit days") for item in vendor]
        evidence += [Evidence(PAYABLES, item.number, "payables credit days") for item in aging]
        resolved = None
        if len(vendor) == len(aging) == 1 and due is not None and support:
            term = _num(vendors, vendor[0], "Credit days")
            if term is not None and term == term.to_integral_value() and 0 <= term <= 3660 and term == _num(payables, aging[0], "Credit days"):
                if all((end - invoice).days == term for _, invoice, end in support):
                    candidate = due - timedelta(days=int(term))
                    if candidate in possible:
                        resolved = candidate
                        evidence += [Evidence(PURCHASE, number, "unambiguous bill with the same supplier term") for number, _, _ in support]
        if resolved is not None:
            plan.dates[row.number] = resolved
        _decide(plan, "ambiguous_invoice_dates", PURCHASE, row.number, "resolved" if resolved else "unresolved",
                "due_date_and_corroborated_credit_terms",
                "Exactly one calendar interpretation matches the due date and corroborated supplier terms."
                if resolved else "Supplier terms and independently readable bills did not establish one date interpretation.", evidence)


def _roster(table: Section, row: Row) -> set[str]:
    raw = value(table, row, "Cashiers")
    return {key for label in re.split(r"[,;/]", raw or "") if (key := name_key(label))}


def _locations(plan: RemediationPlan, tables: dict[str, Section], targets: list[tuple[str, int]]) -> None:
    outlets, sales = tables[OUTLETS], tables[SALES]
    outlet_codes = _groups(outlets, "Outlet code")
    pos_day = defaultdict(list)
    for row in sales.records:
        day = _day(sales, row, "Date")
        pos_day[day, identifier(value(sales, row, "Outlet code"))].append(row)
    signatures = defaultdict(list)
    for (day, code), rows in pos_day.items():
        amounts = [(_num(sales, row, "Cash"), _num(sales, row, "UPI")) for row in rows]
        channels = {identifier(value(sales, row, "Channel")) for row in rows}
        if len(channels) != len(rows) or None in channels or any(None in pair for pair in amounts):
            continue
        cash, upi = (sum((pair[i] for pair in amounts), ZERO) for i in (0, 1))
        if cash or upi:
            signatures[day, cash, upi].append((code, rows))
    rows_by_number = {name: {row.number: row for row in tables[name].records} for name in (PETTY, VARIANCE)}
    aliases = defaultdict(list)
    for sheet, number in targets:
        table, row = tables[sheet], rows_by_number[sheet][number]
        alias = value(table, row, "Outlet")
        confirmed, evidence = None, ()
        if sheet == PETTY:
            matches = outlet_codes.get(identifier(alias), [])
            cashier = name_key(value(table, row, "Paid by (cashier)"))
            if len(matches) == 1 and cashier in _roster(outlets, matches[0]):
                confirmed = matches[0]
                evidence = (Evidence(OUTLETS, confirmed.number, "exact outlet code and cashier roster"),)
            method = "outlet_code_and_cashier_roster"
        else:
            cashier = name_key(value(table, row, "Cashier"))
            totals = (_day(table, row, "Date"), _num(table, row, "Cash as per POS"), _num(table, row, "UPI as per POS"))
            matches = signatures.get(totals, [])
            if len(matches) == 1:
                code, pos = matches[0]
                master = outlet_codes.get(code, [])
                if len(master) == 1 and cashier in _roster(outlets, master[0]):
                    confirmed = master[0]
                    evidence = (Evidence(OUTLETS, confirmed.number, "cashier roster"),
                                *(Evidence(SALES, t.number, "same-day POS tender totals") for t in pos))
            method = "unique_pos_day_tenders_and_cashier_roster"
        aliases[sheet, name_key(alias)].append((number, alias, confirmed, evidence, method))
    for (sheet, _), items in aliases.items():
        canonical = {master.number if master else None for _, _, master, _, _ in items}
        for number, alias, master, evidence, method in items:
            resolved = len(canonical) == 1 and master is not None
            if resolved:
                plan.locations[sheet, number] = LocationChange(master.number, alias, method)
            _decide(plan, "unmatched_locations", sheet, number, "resolved" if resolved else "unresolved", method,
                    "All occurrences of this source label agree with independent outlet evidence." if resolved
                    else "This source label did not agree with one uniquely corroborated outlet across its occurrences.", evidence)


def _tokens(raw: object) -> tuple[str, ...]:
    return tuple((name_key(raw) or "").split())


def identify_narrated_vendor(narration: str | None, names: dict[str, tuple[str, ...]]) -> tuple[str | None, tuple[str, ...]]:
    """Select a unique leading supplier prefix in a supported bank debit narration."""
    tokens = _tokens(narration)
    if len(tokens) < 4 or tokens[0] not in {"neft", "imps", "rtgs", "upi"} or tokens[1] != "dr":
        return None, ()
    party = tokens[2:]
    scores = {}
    for key, name in names.items():
        matched = 0
        for expected, observed in zip(name, party):
            if expected != observed:
                break
            matched += 1
        if matched >= 2:
            scores[key] = matched
    if not scores:
        return None, ()
    width = max(scores.values())
    top = [key for key, size in scores.items() if size == width]
    return (top[0], party[width:]) if len(top) == 1 else (None, ())


def invoice_in_narration(reference: object, tail: tuple[str, ...]) -> bool:
    tokens = _tokens(reference)
    if not tokens or sum(map(len, tokens)) < 3 or not any(ch.isdigit() for token in tokens for ch in token):
        return False
    return any(tail[i:i + len(tokens)] == tokens for i in range(len(tail) - len(tokens) + 1))


def _payments(plan: RemediationPlan, tables: dict[str, Section], missing: set[int], disputed: set[int]) -> None:
    invoices, vendors, bank = (tables[sheet] for sheet in (PURCHASE, VENDORS, BANK))
    all_invoices = {row.number: row for row in invoices.records}
    vendor_rows = _groups(vendors, "Vendor ID")
    names = {key: _tokens(value(vendors, items[0], "Vendor name")) for key, items in vendor_rows.items() if len(items) == 1}
    raw_refs = _groups(invoices, "Payment ref")
    bank_refs = _groups(bank, "Ref no")
    vendor_key = {row.number: identifier(value(invoices, row, "Vendor ID")) for row in invoices.records}
    invoice_keys = defaultdict(list)
    for row in invoices.records:
        invoice_keys[vendor_key[row.number], _tokens(value(invoices, row, "Vendor invoice no"))].append(row.number)
    options = defaultdict(list)
    groups = {}
    for ref, movements in bank_refs.items():
        if len(movements) != 1:
            continue
        movement = movements[0]
        debit, posted = _num(bank, movement, "Withdrawal (Dr)"), _day(bank, movement, "Txn date")
        if debit is None or debit <= ZERO or posted is None or _num(bank, movement, "Deposit (Cr)") is not None:
            continue
        party, tail = identify_narrated_vendor(value(bank, movement, "Narration"), names)
        anchors = raw_refs.get(ref, [])
        if party is None or any(vendor_key[row.number] != party or not _payment_precedes_or_equals(plan, invoices, row, posted) for row in anchors):
            continue
        anchor_amounts = [_num(invoices, row, "Amount paid") for row in anchors]
        if any(amount is None or amount <= ZERO for amount in anchor_amounts):
            continue
        residual = debit - sum(anchor_amounts, ZERO)
        if residual <= ZERO:
            continue
        confirmed, weaker = [], []
        for number in sorted(missing):
            row = all_invoices[number]
            amount = _num(invoices, row, "Amount paid")
            if vendor_key[number] != party or amount is None or amount <= ZERO or amount > residual or not _payment_precedes_or_equals(plan, invoices, row, posted):
                continue
            invoice_no = value(invoices, row, "Vendor invoice no")
            if len(invoice_keys[party, _tokens(invoice_no)]) == 1 and invoice_in_narration(invoice_no, tail):
                confirmed.append(number)
                options[number].append(movement.number)
            elif amount == residual:
                weaker.append(number)
        groups[movement.number] = (party, residual, anchors, confirmed, weaker)

    resolved_debits = {}
    partial_options = defaultdict(list)
    for movement, (party, residual, anchors, confirmed, weaker) in groups.items():
        verified = bool(confirmed) and all(len(options[number]) == 1 for number in confirmed)
        exact = sum((_num(invoices, all_invoices[number], "Amount paid") for number in confirmed), ZERO) == residual
        if verified and exact:
            resolved_debits[movement] = confirmed
            plan.payment_references.update((number, movement) for number in confirmed)
        elif not confirmed and len(weaker) == 1:
            partial_options[weaker[0]].append(movement)
    for number in sorted(missing):
        if number in plan.payment_references:
            movement = plan.payment_references[number]
            group = groups[movement]
            _decide(plan, "missing_vendor_references", PURCHASE, number, "resolved", "bank_narration_invoice_and_exact_group_sum",
                    "The bank identifies the vendor and full invoice token. The eligible invoice group equals the debit exactly.",
                    _payment_evidence(movement, group, vendor_rows, skip=number))
        elif len(partial_options[number]) == 1 and not options[number]:
            movement, = partial_options[number]
            _decide(plan, "missing_vendor_references", PURCHASE, number, "partially_resolved", "unique_vendor_and_residual_candidate",
                    "Vendor, timing, and exact amount agree. The narration lacks a full invoice token, so the reference was not filled.",
                    _payment_evidence(movement, groups[movement], vendor_rows, skip=number))
        else:
            _decide(plan, "missing_vendor_references", PURCHASE, number, "unresolved", "vendor_invoice_and_complete_debit_required",
                    "No unique invoice-evidenced bank group accounts for this recorded payment.")
    for number in sorted(disputed):
        ref = identifier(value(invoices, all_invoices[number], "Payment ref"))
        movements = bank_refs.get(ref, [])
        movement = movements[0].number if len(movements) == 1 else None
        group = groups.get(movement)
        if movement in resolved_debits:
            _decide(plan, "vendor_payment_discrepancies", PURCHASE, number, "resolved", "verified_shared_debit",
                    "Bank narration identifies the missing bill and both recorded paid amounts sum exactly to the referenced debit.",
                    _payment_evidence(movement, group, vendor_rows, skip=number))
        elif group is not None and any(partial_options[item] == [movement] and not options[item] for item in group[4]):
            _decide(plan, "vendor_payment_discrepancies", PURCHASE, number, "partially_resolved", "possible_shared_debit",
                    "An additional bill from the same vendor explains the residual, but the bank text does not identify that invoice.",
                    _payment_evidence(movement, group, vendor_rows, skip=number))
        else:
            evidence = [Evidence(BANK, movement, "referenced debit")] if movement else []
            _decide(plan, "vendor_payment_discrepancies", PURCHASE, number, "unresolved", "complete_debit_evidence_required",
                    "The bank debit remains larger than the invoice allocations supported by evidence.", evidence)


def _payment_precedes_or_equals(plan: RemediationPlan, invoices: Section, row: Row, posted: date) -> bool:
    billed = plan.dates.get(row.number) or _day(invoices, row, "Invoice date")
    return billed is not None and billed <= posted


def _payment_evidence(movement: int, group: tuple, vendors: dict[str, list[Row]], *, skip: int) -> tuple[Evidence, ...]:
    party, _, anchors, confirmed, weaker = group
    others = [*(row.number for row in anchors), *(confirmed or weaker)]
    return (Evidence(BANK, movement, "debit amount, reference, and narration"),
            Evidence(VENDORS, vendors[party][0].number, "unique supplier prefix"),
            *(Evidence(PURCHASE, number, "other bill in the debit group") for number in others if number != skip))


def _tax_rounding(plan: RemediationPlan, tables: dict[str, Section], targets: set[int]) -> None:
    payouts, sales, outlets = (tables[name] for name in (PAYOUTS, SALES, OUTLETS))
    locations = platform_outlets(outlets)
    daily = defaultdict(list)
    for row in sales.records:
        daily[identifier(value(sales, row, "Outlet code")), identifier(value(sales, row, "Channel"))].append(row)
    for row in payouts.records:
        if row.number not in targets:
            continue
        platform, token = platform_key(payouts, row)
        codes = locations.get((platform, token), set())
        start, end = _day(payouts, row, "Period from"), _day(payouts, row, "Period to")
        detail = []
        if len(codes) == 1 and start and end and end >= start:
            detail = [item for item in daily[next(iter(codes)), platform]
                      if (day := _day(sales, item, "Date")) and start <= day <= end]
        dates = {_day(sales, item, "Date") for item in detail}
        charges = [(_num(sales, item, "Aggregator commission"), _num(sales, item, "GST on commission")) for item in detail]
        proven = bool(detail) and len(dates) == len(detail) == (end - start).days + 1
        if proven and all(fee is not None and tax is not None for fee, tax in charges):
            rate = Decimal("0.18")
            proven = (all((fee * rate).quantize(CENT, rounding=ROUND_HALF_UP) == tax for fee, tax in charges)
                      and sum((fee for fee, _ in charges), ZERO) == _num(payouts, row, "Commission")
                      and sum((tax for _, tax in charges), ZERO) == _num(payouts, row, "GST on commission (18%)"))
        else:
            proven = False
        _decide(plan, "commission_tax_rounding", PAYOUTS, row.number, "valid_business_exception" if proven else "unresolved",
                "round_each_pos_day_then_sum_period",
                "Each daily tax equals its rounded commission tax, and daily fees and tax sum exactly to the settlement."
                if proven else "The complete daily fee and tax sequence did not uniquely reproduce the reported settlement amounts.",
                (Evidence(SALES, item.number, "daily commission and rounded tax") for item in detail))
