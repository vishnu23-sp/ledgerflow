"""Compare independently keyed financial sources and workbook controls."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
import re
from typing import Iterable

from ledgerflow.ingestion.explore import Row, Section
from ledgerflow.ingestion.quality import (
    Audit, CENT, ZERO, check_date, decimal_number, identifier, name_index, resolve_name, value,
)


def _amount(section: Section, row: Row, heading: str) -> Decimal | None:
    return decimal_number(value(section, row, heading))


def _total(section: Section, rows: Iterable[Row], heading: str) -> Decimal | None:
    total = ZERO
    for row in rows:
        amount = _amount(section, row, heading)
        if amount is None:
            return None
        total += amount
    return total


def _day(section: Section, row: Row, heading: str) -> date | None:
    return check_date(value(section, row, heading))[1]


def _group(section: Section, heading: str, *, raw_label: bool = False) -> dict[str, list[Row]]:
    groups = defaultdict(list)
    for row in section.records:
        raw = value(section, row, heading)
        key = raw.casefold() if raw_label and isinstance(raw, str) else identifier(raw)
        if key:
            groups[key].append(row)
    return dict(groups)


def _unequal(observed: Decimal | None, expected: Decimal | None, tolerance: Decimal = CENT) -> bool:
    return observed is not None and expected is not None and abs(observed - expected) > tolerance


def bank_narration_tokens(narration: str) -> set[str]:
    """Use complete tokens so that a partial bank reference cannot match."""
    return set(re.findall(r"[a-z0-9]+", narration.casefold()))


def audit_reconciliation(audit: Audit, tables: dict[str, Section], summaries: tuple[Section, ...], cutoff: date) -> None:
    _bank(audit, tables)
    _sales_to_settlements(audit, tables)
    _other_sales_links(audit, tables)
    _payables(audit, tables, cutoff)
    _summary(audit, tables, summaries)


def _bank(audit: Audit, tables: dict[str, Section]) -> None:
    bank = tables["Bank statement"]
    issues = defaultdict(list)
    ref_index = _group(bank, "Ref no")
    payout_credits = defaultdict(list)
    opening_rows = [row for row in bank.summary_rows if identifier(value(bank, row, "Narration")) == "opening balance"]
    balance = _amount(bank, opening_rows[0], "Balance") if len(opening_rows) == 1 else None
    current = tables["Bank accounts"]
    openings = [row for row in current.records if identifier(value(current, row, "Type")) == "current account"]
    opening_field, = (heading for heading in current.headings if heading.startswith("Opening balance"))
    if len(openings) == 1 and _unequal(balance, _amount(current, openings[0], opening_field)):
        audit.flag("opening_bank_control_difference", "Bank accounts", (opening_field,), (openings[0].number,), "confirmed_difference", "high")
    checked = 0
    for row in bank.records:
        credit = _amount(bank, row, "Deposit (Cr)")
        debit = _amount(bank, row, "Withdrawal (Dr)")
        closing = _amount(bank, row, "Balance")
        if (credit is None) == (debit is None):
            issues["bank_amount_direction_not_exclusive"].append(row.number)
        if balance is not None and closing is not None and (credit is not None or debit is not None):
            checked += 1
            if _unequal(closing, balance + (credit or ZERO) - (debit or ZERO)):
                issues["bank_running_balance_difference"].append(row.number)
        balance = closing
        narration = value(bank, row, "Narration")
        if credit is not None and credit > 0 and isinstance(narration, str):
            for token in bank_narration_tokens(narration):
                payout_credits[token].append(row)
    audit.metrics["bank_statement_movements_checked"] = checked
    for code, rows in issues.items():
        audit.flag(code, "Bank statement", ("Deposit (Cr)", "Withdrawal (Dr)", "Balance"), rows, "confirmed_difference", "high")

    payout = tables["Aggregator payouts"]
    matching = defaultdict(list)
    matched = 0
    for row in payout.records:
        reference = identifier(value(payout, row, "UTR"))
        if not reference:
            continue
        candidates = {bank_row.number: bank_row for bank_row in payout_credits.get(reference, [])}
        for bank_row in ref_index.get(reference, []):
            if (_amount(bank, bank_row, "Deposit (Cr)") or ZERO) > 0:
                candidates[bank_row.number] = bank_row
        if len(candidates) != 1:
            matching["payout_bank_match_ambiguous" if candidates else "payout_bank_match_missing"].append(row.number)
            continue
        matched += 1
        bank_row = next(iter(candidates.values()))
        if _unequal(_amount(payout, row, "Amount received"), _amount(bank, bank_row, "Deposit (Cr)")):
            matching["payout_bank_amount_difference"].append(row.number)
        payout_date = _day(payout, row, "Payout date")
        if payout_date and payout_date not in {_day(bank, bank_row, "Txn date"), _day(bank, bank_row, "Value date")}:
            matching["payout_bank_date_difference"].append(row.number)
    audit.metrics["payouts_with_unique_bank_credit"] = matched
    for code, rows in matching.items():
        audit.flag(code, "Aggregator payouts", ("UTR", "Amount received", "Payout date"), rows, "cross_source_difference", "high")

    purchases = tables["Purchase invoices"]
    groups = _group(purchases, "Payment ref")
    found = defaultdict(list)
    matched = 0
    for reference, invoices in groups.items():
        if len(invoices) > 1:
            found["payment_reference_shared"].extend(row.number for row in invoices)
        candidates = [row for row in ref_index.get(reference, []) if (_amount(bank, row, "Withdrawal (Dr)") or ZERO) > 0]
        if len(candidates) != 1:
            found["vendor_bank_match_ambiguous" if candidates else "vendor_bank_match_missing"].extend(row.number for row in invoices)
            continue
        matched += 1
        if _unequal(_total(purchases, invoices, "Amount paid"), _amount(bank, candidates[0], "Withdrawal (Dr)")):
            found["vendor_payment_group_amount_difference"].extend(row.number for row in invoices)
    audit.metrics["vendor_payment_reference_groups"] = len(groups)
    audit.metrics["vendor_payment_groups_with_unique_bank_debit"] = matched
    for code, rows in found.items():
        audit.flag(code, "Purchase invoices", ("Payment ref", "Amount paid"), rows,
                   "valid_relationship_candidate" if code == "payment_reference_shared" else "cross_source_difference",
                   "low" if code == "payment_reference_shared" else "high")


def _sales_to_settlements(audit: Audit, tables: dict[str, Section]) -> None:
    from ledgerflow.ingestion.restaurant_checks import platform_key, platform_outlets

    pos = tables["Daily sales"]
    payout = tables["Aggregator payouts"]
    index = platform_outlets(tables["Outlets"])
    sales = defaultdict(list)
    for row in pos.records:
        sales[identifier(value(pos, row, "Outlet code")), identifier(value(pos, row, "Channel"))].append(row)
    metrics = (
        ("Orders", "Orders"), ("Net order value", "Net sales"), ("Commission", "Aggregator commission"),
        ("GST on commission (18%)", "GST on commission"), ("Penalties", "Penalties"),
    )
    flags = defaultdict(list)
    covered = defaultdict(list)
    checked = 0
    for row in payout.records:
        platform, token = platform_key(payout, row)
        outlets = index.get((platform, token), set())
        start = _day(payout, row, "Period from")
        end = _day(payout, row, "Period to")
        if start is None or end is None or end < start:
            flags["invalid_or_unresolved_settlement_period"].append(row.number)
            continue
        if len(outlets) != 1:
            continue
        key = (next(iter(outlets)), platform)
        covered[key].append((start, end, row.number))
        comparable = [item for item in sales.get(key, []) if (day := _day(pos, item, "Date")) and start <= day <= end]
        if not comparable:
            flags["settlement_period_without_pos_rows"].append(row.number)
            continue
        checked += 1
        for target, source in metrics:
            observed, expected = _amount(payout, row, target), _total(pos, comparable, source)
            if observed is None or expected is None:
                flags["settlement_comparison_inputs_unavailable"].append(row.number)
            elif _unequal(observed, expected, ZERO if target == "Orders" else CENT):
                flags[f"settlement_pos_{target}"].append(row.number)
    for windows in covered.values():
        latest = None
        for start, end, number in sorted(windows):
            if latest and start <= latest[0]:
                flags["overlapping_settlement_period"].extend((number, latest[1]))
            if latest is None or end > latest[0]:
                latest = end, number
    from_columns = ("Restaurant ID", "Period from", "Period to")
    for code, rows in flags.items():
        audit.flag(code, "Aggregator payouts", (*from_columns, code.removeprefix("settlement_pos_")) if code.startswith("settlement_pos_") else from_columns,
                   rows, "cross_source_difference", "medium")
    audit.metrics["settlement_periods_compared_to_pos"] = checked
    uncovered = []
    for key, rows in sales.items():
        if key[1] not in {"swiggy", "zomato"}:
            continue
        for row in rows:
            day = _day(pos, row, "Date")
            if day and not any(start <= day <= end for start, end, _ in covered.get(key, [])):
                uncovered.append(row.number)
    audit.flag("pos_sales_day_outside_settlement_windows", "Daily sales", ("Date", "Outlet code", "Channel"), uncovered, "coverage_gap", "medium")


def aging_bucket(due: date, cutoff: date) -> str:
    days = (cutoff - due).days
    for limit, heading in ((0, "Not yet due"), (30, "Overdue 1-30 days"), (60, "Overdue 31-60 days"), (90, "Overdue 61-90 days")):
        if days <= limit:
            return heading
    return "Overdue 90+ days"


def _payables(audit: Audit, tables: dict[str, Section], cutoff: date) -> None:
    purchases, payables = tables["Purchase invoices"], tables["Vendor payables"]
    invoices_by_vendor = _group(purchases, "Vendor ID")
    control_vendors = _group(payables, "Vendor ID")
    missing_vendor_rows = [row.number for key in invoices_by_vendor.keys() - control_vendors.keys() for row in invoices_by_vendor[key]]
    audit.flag("purchase_vendor_absent_from_payables_control", "Purchase invoices", ("Vendor ID",), missing_vendor_rows, "coverage_gap", "high")
    failures = defaultdict(list)
    for row in payables.records:
        invoices = invoices_by_vendor.get(identifier(value(payables, row, "Vendor ID")), [])
        for heading, expected in (("No. of bills", Decimal(len(invoices))), ("Invoiced", _total(purchases, invoices, "Invoice total")),
                                  ("Paid", _total(purchases, invoices, "Amount paid")), ("Outstanding", _total(purchases, invoices, "Balance due"))):
            if _unequal(_amount(payables, row, heading), expected):
                failures[heading].append(row.number)
        buckets = defaultdict(Decimal)
        complete = True
        for invoice in invoices:
            due, amount = _day(purchases, invoice, "Due date"), _amount(purchases, invoice, "Balance due")
            if due is None or amount is None:
                complete = False
                continue
            buckets[aging_bucket(due, cutoff)] += amount
        if complete:
            for heading in payables.headings[8:]:
                if _unequal(_amount(payables, row, heading), buckets[heading]):
                    failures[heading].append(row.number)
        else:
            audit.flag("vendor_aging_inputs_unavailable", "Vendor payables", ("Vendor ID",), (row.number,))
    audit.metrics["vendor_payables_rows_compared"] = len(payables.records)
    for heading, rows in failures.items():
        audit.flag("vendor_payables_control_difference", "Vendor payables", (heading,), rows, "confirmed_difference", "high")
    if len(payables.summary_rows) == 1:
        control = payables.summary_rows[0]
        for heading in payables.headings[4:]:
            if _unequal(_amount(payables, control, heading), _total(payables, payables.records, heading)):
                audit.flag("payables_total_row_difference", "Vendor payables", (heading,), (control.number,), "confirmed_difference", "high")


def _summary(audit: Audit, tables: dict[str, Section], summaries: tuple[Section, ...]) -> None:
    pos, purchases, catering = (tables[name] for name in ("Daily sales", "Purchase invoices", "Catering invoices"))
    payout, bank = (tables[name] for name in ("Aggregator payouts", "Bank statement"))
    outlet, channel, locations, balances = summaries
    mismatches = defaultdict(list)
    counted = 0
    for summary, grouping in ((outlet, "Outlet"), (channel, "Channel")):
        months = {heading: datetime.strptime(heading, "%b-%Y").date() for heading in summary.headings[1:-1]}
        scope = {(month.year, month.month) for month in months.values()}
        grouped = _group(pos, grouping, raw_label=True)
        labelled = _group(summary, grouping, raw_label=True)
        outside = [item.number for key in grouped.keys() - labelled.keys() for item in grouped[key]]
        audit.flag(f"pos_label_outside_summary_{grouping.lower()}", "Daily sales", (grouping, "Net sales"), outside, "coverage_gap", "high")
        for row in summary.records:
            name = value(summary, row, grouping).casefold()
            details = grouped.get(name, [])
            for month, period in months.items():
                matching = [item for item in details if (day := _day(pos, item, "Date")) and (day.year, day.month) == (period.year, period.month)]
                counted += 1
                if _unequal(_amount(summary, row, month), _total(pos, matching, "Net sales")):
                    mismatches[f"sales_by_{grouping.lower()}"].append(row.number)
            cells = [_amount(summary, row, month) for month in months]
            if all(number is not None for number in cells) and _unequal(_amount(summary, row, "Total"), sum(cells, ZERO)):
                mismatches[f"sales_by_{grouping.lower()}_row_total"].append(row.number)
        for total in summary.summary_rows:
            relevant = [row for row in pos.records if (day := _day(pos, row, "Date")) and (day.year, day.month) in scope]
            if _unequal(_amount(summary, total, "Total"), _total(pos, relevant, "Net sales")):
                mismatches[f"sales_by_{grouping.lower()}_grand_total"].append(total.number)
            for month, period in months.items():
                matching = [row for row in relevant if (day := _day(pos, row, "Date")) and (day.year, day.month) == (period.year, period.month)]
                if _unequal(_amount(summary, total, month), _total(pos, matching, "Net sales")):
                    mismatches[f"sales_by_{grouping.lower()}_monthly_totals"].append(total.number)
    by_location = _group(purchases, "Bill to", raw_label=True)
    named_locations = _group(locations, "Bill to", raw_label=True)
    audit.flag("purchase_location_outside_summary", "Purchase invoices", ("Bill to", "Invoice total"),
               (item.number for key in by_location.keys() - named_locations.keys() for item in by_location[key]), "coverage_gap", "high")
    for row in locations.records:
        invoices = by_location.get(value(locations, row, "Bill to").casefold(), [])
        for control, detail in (("Invoices", None), ("Invoice total", "Invoice total"), ("Paid", "Amount paid"), ("Balance due", "Balance due")):
            expected = Decimal(len(invoices)) if detail is None else _total(purchases, invoices, detail)
            counted += 1
            if _unequal(_amount(locations, row, control), expected):
                mismatches[f"purchases_{control}"].append(row.number)
    for row in locations.summary_rows:
        for control, detail in (("Invoices", None), ("Invoice total", "Invoice total"), ("Paid", "Amount paid"), ("Balance due", "Balance due")):
            expected = Decimal(len(purchases.records)) if detail is None else _total(purchases, purchases.records, detail)
            if _unequal(_amount(locations, row, control), expected):
                mismatches["purchases_grand_total"].append(row.number)
    pending = [row for row in payout.records if identifier(value(payout, row, "Status")) in {"not received", "pending - not yet due"}]
    short = [row for row in payout.records if identifier(value(payout, row, "Status")) == "short received"]
    short_sum = _total(payout, short, "Difference")
    controls = {
        "vendor payables outstanding": _total(purchases, purchases.records, "Balance due"),
        "catering receivable": _total(catering, catering.records, "Balance"),
        "aggregator payouts not yet received": _total(payout, pending, "Payout expected"),
        "aggregator short receipts": -short_sum if short_sum is not None else None,
        "bank closing balance": _amount(bank, bank.records[-1], "Balance") if bank.records else None,
    }
    for row in balances.records:
        label = identifier(value(balances, row, "Item"))
        counted += 1
        if label not in controls or controls[label] is None:
            mismatches["open_balance_control_not_comparable"].append(row.number)
        elif _unequal(_amount(balances, row, "Amount"), controls[label]):
            mismatches["open_balance_control_difference"].append(row.number)
    audit.metrics["summary_detail_cells_compared"] = counted
    for code, rows in mismatches.items():
        audit.flag(f"summary_{code}", "Summary", (), rows, "confirmed_difference", "high")


def _other_sales_links(audit: Audit, tables: dict[str, Section]) -> None:
    outlets, pos = tables["Outlets"], tables["Daily sales"]
    index = name_index(outlets, "Outlet", "Outlet code")
    daily = defaultdict(list)
    catering_pos = defaultdict(list)
    for row in pos.records:
        key = (identifier(value(pos, row, "Outlet code")), _day(pos, row, "Date"))
        daily[key].append(row)
        if identifier(value(pos, row, "Channel")) == "catering":
            catering_pos[key].append(row)
    for name, location, date_field, pairs, source in (
        ("Catering invoices", "Billed by outlet", "Event date", (("Net", "Net sales"),), catering_pos),
        ("Cash-UPI variance", "Outlet", "Date", (("Cash as per POS", "Cash"), ("UPI as per POS", "UPI")), daily),
    ):
        table = tables[name]
        event_rows = defaultdict(list)
        missing_groups = []
        for row in table.records:
            _, code = resolve_name(value(table, row, location), index)
            day = _day(table, row, date_field)
            if code is not None and day is not None:
                event_rows[code, day].append(row)
            else:
                missing_groups.append(row.number)
        failures = defaultdict(list)
        for key, rows in event_rows.items():
            if key not in source:
                missing_groups.extend(item.number for item in rows)
                continue
            for local, detail in pairs:
                if _unequal(_total(table, rows, local), _total(pos, source[key], detail)):
                    failures[local].extend(item.number for item in rows)
        audit.metrics.setdefault("pos_groups_compared", {})[name] = sum(key in source for key in event_rows)
        audit.flag("no_comparable_pos_group", name, (location, date_field), missing_groups, "coverage_gap", "medium")
        for heading, rows in failures.items():
            audit.flag("outlet_day_pos_difference", name, (location, date_field, heading), rows, "grain_or_value_difference", "medium")
