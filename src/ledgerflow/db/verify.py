from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

import duckdb
from openpyxl.utils import get_column_letter

from ledgerflow.db import open_database
from ledgerflow.ingestion.explore import Section, Sheet, read_workbook, sections
from ledgerflow.ingestion.load import workbook_counts
from ledgerflow.ingestion.normalization_profile import MONEY_FIELDS, TABLES
from ledgerflow.ingestion.controls import add_controls
from ledgerflow.ingestion.normalize import PreparedWorkbook, _json_value
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import ZERO, check_date, decimal_number, identifier, name_key, value
from ledgerflow.ingestion.remediation_rules import (
    BANK, OUTLETS, PETTY, PURCHASE, REVIEW_VERSION, VARIANCE, RemediationPlan, plan_remediation,
)
from ledgerflow.ingestion.restaurant_checks import audit_restaurant
from ledgerflow.ingestion.validation import propose_verified_allocations


@dataclass
class IntegrityReport:
    workbook_id: UUID
    sha256: str
    table_counts: dict[str, int]
    checks: dict[str, int] = field(default_factory=dict)
    financial_totals: dict[str, Decimal | int | None] = field(default_factory=dict)
    open_items: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def check(self, category: str, condition: bool, context: str) -> None:
        self.checks[category] = self.checks.get(category, 0) + 1
        if not condition:
            self.failures.append(context)


def verify_database(workbook_path: Path, database_path: Path) -> IntegrityReport:
    blob = workbook_path.read_bytes()
    with open_database(database_path, read_only=True) as database:
        return verify_snapshot(database, read_workbook(blob), sha256(blob).hexdigest())


def verify_snapshot(database: duckdb.DuckDBPyConnection, sheets: dict[str, Sheet], digest: str,
                    findings: list[dict] | None = None) -> IntegrityReport:
    """Verify an existing snapshot, including uncommitted changes on this connection."""
    matched = database.execute("SELECT workbook_id, reporting_date FROM ledgerflow.raw_workbook WHERE sha256 = ?", [digest]).fetchone()
    if matched is None:
        raise ValueError("No committed snapshot matches the supplied workbook checksum.")
    book, reporting_date = matched
    report = IntegrityReport(book, digest, workbook_counts(database, book))
    report.check("workbook_reporting_date", reporting_date == check_date(sheets["Vendor payables"].rows[0].cell(2).effective_value)[1],
                 "Reporting date differs from the payables control.")
    _check_raw(database, report, sheets)
    _check_facts(database, report, sheets)
    _check_reported_cells(database, report, sheets)
    _check_totals(database, report, sheets)
    _check_bank(database, report)
    _check_allocation_coverage(database, report, reporting_date)
    if findings is None:
        findings = audit_restaurant(sheets)["findings"]
    _check_audit_coverage(database, report, sheets, findings)
    _open_items(database, report)
    return report


def _check_raw(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet]) -> None:
    ordered = database.execute("""
        SELECT sheet_name FROM ledgerflow.raw_worksheet WHERE workbook_id = ? ORDER BY sheet_position
    """, [report.workbook_id]).fetchall()
    report.check("worksheet_inventory", [name for name, in ordered] == list(sheets), "Stored worksheet names or order differ.")
    stored = {(name, row): json.loads(cells) for name, row, cells in database.execute("""
        SELECT sheet_name, excel_row, cells FROM ledgerflow.raw_source_row WHERE workbook_id = ?
    """, [report.workbook_id]).fetchall()}
    report.check("raw_coordinates", len(stored) == sum(len(sheet.rows) for sheet in sheets.values()), "Raw row count differs.")
    for name, sheet in sheets.items():
        for row in sheet.rows:
            location = f"{name} row {row.number}"
            raw = stored.get((name, row.number))
            values = [(get_column_letter(index), cell) for index, cell in enumerate(row.cells, 1) if cell.value is not None]
            report.check("raw_coordinates", raw is not None and len(raw) == len(values), f"Stored cell coverage differs at {location}.")
            if raw is None:
                continue
            for column, cell in values:
                saved = raw.get(column, {})
                matches = saved.get("type") == cell.kind and saved.get("number_format") == cell.number_format
                if cell.kind == "f":
                    matches = matches and saved.get("formula") == _json_value(cell.value) and saved.get("cached") == _json_value(cell.cached)
                    category = "formula_provenance"
                else:
                    matches = matches and saved.get("value") == _json_value(cell.value)
                    category = "raw_cell_provenance"
                report.check(category, matches, f"Stored cell evidence differs at {location}, column {column}.")


def _check_facts(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet]) -> None:
    exclusions = {(name, row) for name, row in database.execute("""
        SELECT r.sheet_name, r.excel_row FROM ledgerflow.audit_data_issue AS i
        JOIN ledgerflow.raw_source_row AS r USING (workbook_id, source_row_id)
        WHERE i.workbook_id = ? AND starts_with(i.issue_code, 'raw_only_')
    """, [report.workbook_id]).fetchall()}
    for spec in TABLES:
        if not spec.table.startswith("fact_"):
            continue
        block, = sections(sheets[spec.sheet], RESTAURANT_LAYOUT[spec.sheet])
        original = {row.number: row for row in block.records}
        fields = [name for name in spec.fields if name in MONEY_FIELDS or name == "gst_rate"]
        selected = ", ".join(f"f.{name}" for name in fields)
        stored = database.execute(f"""
            SELECT r.sheet_name, r.excel_row, r.row_role, {selected}
            FROM ledgerflow.{spec.table} AS f JOIN ledgerflow.raw_source_row AS r USING (workbook_id, source_row_id)
            WHERE f.workbook_id = ?
        """, [report.workbook_id]).fetchall()
        expected = {(spec.sheet, row_number) for row_number in original if (spec.sheet, row_number) not in exclusions}
        found = {(name, number) for name, number, _, *_ in stored}
        report.check("fact_source_coverage", len(stored) == len(found) and found == expected,
                     f"Fact-to-worksheet coverage differs for {spec.table}.")
        for name, number, role, *amounts in stored:
            if name != spec.sheet or number not in original or role != "detail":
                report.check("fact_source_rows", False, f"Unexpected transaction evidence in {spec.table}.")
                continue
            report.check("fact_source_rows", True, "")
            source = original[number]
            for field_name, amount in zip(fields, amounts, strict=True):
                expected_amount = decimal_number(value(block, source, spec.fields[field_name]), allow_text=True)
                report.check("fact_amounts", amount == expected_amount,
                             f"Persisted amount differs in {spec.table}.{field_name} at Excel row {number}.")


def _check_reported_cells(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet]) -> None:
    cutoff, = _totals_row(database, report.workbook_id, "SELECT reporting_date FROM ledgerflow.raw_workbook WHERE workbook_id = ?")
    reference = PreparedWorkbook(report.workbook_id, report.sha256, cutoff)
    reference.source_ids = {(name, row): key for name, row, key in database.execute("""
        SELECT sheet_name, excel_row, source_row_id FROM ledgerflow.raw_source_row WHERE workbook_id = ?
    """, [report.workbook_id]).fetchall()}
    layout = {name: sections(sheets[name], RESTAURANT_LAYOUT[name]) for name in ("Summary", "Vendor payables", "Bank accounts", "Bank statement")}
    add_controls(reference, layout)
    expected = {(item["source_row_id"], item["source_column"]) for item in reference.rows("control_reported_metric")}
    imported = database.execute("""
        SELECT r.sheet_name, r.excel_row, m.source_row_id, m.source_column, m.reported_value
        FROM ledgerflow.control_reported_metric AS m JOIN ledgerflow.raw_source_row AS r USING (workbook_id, source_row_id)
        WHERE m.workbook_id = ?
    """, [report.workbook_id]).fetchall()
    report.check("reported_control_coverage", expected == {(source, column) for _, _, source, column, _ in imported},
                 "The persisted control cells do not cover the workbook's usable control cells.")
    for name, row, _, column, reported in imported:
        source = sheets[name].rows[row - 1].cell(column).effective_value
        report.check("reported_control_cells", reported == decimal_number(source, allow_text=True),
                     f"Reported metric differs from Excel at {name} row {row}, column {column}.")


def _row_total(section: Section, heading: str) -> Decimal | None:
    return decimal_number(value(section, section.summary_rows[0], heading)) if len(section.summary_rows) == 1 else None


def _totals_row(database: duckdb.DuckDBPyConnection, book: UUID, query: str) -> tuple:
    return database.execute(query, [book]).fetchone()


def _check_totals(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet]) -> None:
    book = report.workbook_id
    outlets, channels, purchases, balances = sections(sheets["Summary"], RESTAURANT_LAYOUT["Summary"])
    payables, = sections(sheets["Vendor payables"], RESTAURANT_LAYOUT["Vendor payables"])
    balance_controls = {identifier(value(balances, row, "Item")): decimal_number(value(balances, row, "Amount")) for row in balances.records}
    net, orders = _totals_row(database, book, "SELECT sum(net_sales), sum(orders) FROM ledgerflow.fact_daily_sale WHERE workbook_id = ?")
    invoice_total, paid, outstanding = _totals_row(database, book, """
        SELECT sum(invoice_total), sum(amount_paid), sum(invoice_total - amount_paid)
        FROM ledgerflow.fact_purchase_invoice WHERE workbook_id = ?
    """)
    catering, = _totals_row(database, book, """
        SELECT sum(invoice_total - amount_received) FROM ledgerflow.fact_catering_invoice WHERE workbook_id = ?
    """)
    expected, received, pending, missing, short = _totals_row(database, book, """
        SELECT sum(expected_payout), sum(amount_received),
               sum(expected_payout) FILTER (WHERE lower(source_status) = 'pending - not yet due'),
               sum(expected_payout) FILTER (WHERE lower(source_status) = 'not received'),
               sum(expected_payout - amount_received) FILTER (WHERE lower(source_status) = 'short received')
        FROM ledgerflow.fact_aggregator_payout WHERE workbook_id = ?
    """)
    report.financial_totals.update(net_sales=net, orders=orders, purchase_invoice_total=invoice_total,
                                   purchase_amount_paid=paid, vendor_outstanding=outstanding, catering_receivable_full_tab=catering,
                                   expected_payouts=expected, received_payouts=received, pending_payouts=pending,
                                   not_received_payouts=missing, short_payouts=short)
    for label, stored, source in (
        ("net sales by outlet", net, _row_total(outlets, "Total")),
        ("net sales by channel", net, _row_total(channels, "Total")),
        ("purchase invoice total", invoice_total, _row_total(purchases, "Invoice total")),
        ("purchase amount paid", paid, _row_total(purchases, "Paid")),
        ("purchase balance due", outstanding, _row_total(purchases, "Balance due")),
        ("vendor outstanding from aging", outstanding, _row_total(payables, "Outstanding")),
        ("vendor outstanding from Summary", outstanding, balance_controls.get("vendor payables outstanding")),
        ("catering receivables", catering, balance_controls.get("catering receivable")),
        ("aggregator missing and pending", (pending or ZERO) + (missing or ZERO), balance_controls.get("aggregator payouts not yet received")),
        ("aggregator short receipts", short, balance_controls.get("aggregator short receipts")),
    ):
        report.check("independent_financial_totals", source is not None and stored == source, f"Financial control differs for {label}.")
    _check_sales_groups(database, report, outlets, "source_outlet_name")
    _check_sales_groups(database, report, channels, "channel")
    _check_purchase_groups(database, report, purchases)
    _check_vendor_groups(database, report, payables, sheets)


def _check_sales_groups(database: duckdb.DuckDBPyConnection, report: IntegrityReport, control: Section, field: str) -> None:
    groups = {(label, month): amount for label, month, amount in database.execute(f"""
        SELECT lower({field}), CAST(date_trunc('month', sale_date) AS DATE), sum(net_sales)
        FROM ledgerflow.fact_daily_sale WHERE workbook_id = ? GROUP BY 1, 2
    """, [report.workbook_id]).fetchall()}
    checked = set()
    for row in control.records:
        label = identifier(row.cell(1).effective_value)
        for heading in control.headings[1:-1]:
            month = datetime.strptime(heading, "%b-%Y").date()
            expected = decimal_number(value(control, row, heading))
            key = label, month
            checked.add(key)
            report.check("sales_detail_controls", expected is not None and groups.get(key, ZERO) == expected,
                         f"Sales control differs at Summary row {row.number} for {heading}.")
    report.check("sales_group_coverage", groups.keys() <= checked, f"Unrepresented monthly sales groups for {field}.")


def _check_vendor_groups(database: duckdb.DuckDBPyConnection, report: IntegrityReport,
                         payables: Section, sheets: dict[str, Sheet]) -> None:
    cutoff = check_date(sheets["Vendor payables"].rows[0].cell(2).effective_value)[1]
    groups = {key: amounts for key, *amounts in database.execute("""
        WITH invoice_data AS (
            SELECT lower(v.vendor_code) AS vendor_code, p.invoice_total, p.amount_paid,
                p.invoice_total - p.amount_paid AS balance, date_diff('day', p.due_date, ?) AS age
            FROM ledgerflow.fact_purchase_invoice AS p
            JOIN ledgerflow.dim_vendor AS v USING (workbook_id, vendor_id)
            WHERE p.workbook_id = ?
        )
        SELECT vendor_code, count(*), sum(invoice_total), sum(amount_paid), sum(balance),
            coalesce(sum(balance) FILTER (WHERE age <= 0), 0),
            coalesce(sum(balance) FILTER (WHERE age BETWEEN 1 AND 30), 0),
            coalesce(sum(balance) FILTER (WHERE age BETWEEN 31 AND 60), 0),
            coalesce(sum(balance) FILTER (WHERE age BETWEEN 61 AND 90), 0),
            coalesce(sum(balance) FILTER (WHERE age > 90), 0)
        FROM invoice_data GROUP BY vendor_code
    """, [cutoff, report.workbook_id]).fetchall()}
    covered = set()
    for row in payables.records:
        vendor = identifier(row.cell(1).effective_value)
        covered.add(vendor)
        for column, observed in enumerate(groups.get(vendor, [ZERO] * 9), 5):
            expected = decimal_number(row.cell(column).effective_value)
            report.check("vendor_aging_controls", observed == expected,
                         f"Vendor payables control differs at Excel row {row.number}, column {column}.")
    report.check("vendor_group_coverage", groups.keys() <= covered, "An invoiced vendor is absent from the payables control.")


def _check_purchase_groups(database: duckdb.DuckDBPyConnection, report: IntegrityReport, control: Section) -> None:
    groups = {key: amounts for key, *amounts in database.execute("""
        SELECT lower(source_bill_to), count(*), sum(invoice_total), sum(amount_paid), sum(invoice_total - amount_paid)
        FROM ledgerflow.fact_purchase_invoice WHERE workbook_id = ? GROUP BY 1
    """, [report.workbook_id]).fetchall()}
    covered = set()
    for row in control.records:
        location = identifier(row.cell(1).effective_value)
        covered.add(location)
        for column, observed in enumerate(groups.get(location, [ZERO] * 4), 2):
            report.check("purchase_location_controls", observed == decimal_number(row.cell(column).effective_value),
                         f"Purchase location control differs at Summary row {row.number}, column {column}.")
    report.check("purchase_group_coverage", groups.keys() <= covered, "A purchase location is absent from the Summary control.")


def _check_bank(database: duckdb.DuckDBPyConnection, report: IntegrityReport) -> None:
    book = report.workbook_id
    open_amount, closing, deposits, withdrawals, checked, failures = _totals_row(database, book, """
        WITH scope AS (SELECT ?::UUID AS workbook_id), opening AS (
            SELECT max(reported_value) AS amount FROM ledgerflow.control_reported_metric
            WHERE workbook_id = (SELECT workbook_id FROM scope) AND metric_name = 'statement opening balance'
        ), movements AS (
            SELECT r.excel_row, b.reported_balance, b.deposit, b.withdrawal,
                sum(coalesce(b.deposit, 0) - coalesce(b.withdrawal, 0)) OVER (ORDER BY r.excel_row) AS change
            FROM ledgerflow.fact_bank_transaction AS b JOIN ledgerflow.raw_source_row AS r USING (workbook_id, source_row_id)
            WHERE b.workbook_id = (SELECT workbook_id FROM scope)
        )
        SELECT max(opening.amount), arg_max(reported_balance, excel_row), sum(deposit), sum(withdrawal), count(*),
            count(*) FILTER (WHERE reported_balance IS DISTINCT FROM opening.amount + change)
        FROM movements CROSS JOIN opening
    """)
    report.financial_totals.update(bank_opening=open_amount, bank_closing=closing, bank_deposits=deposits, bank_withdrawals=withdrawals)
    report.check("bank_running_balance", open_amount is not None and checked == report.table_counts["fact_bank_transaction"] and failures == 0,
                 "One or more bank running balances, or the opening balance, could not be confirmed.")
    report.checks["bank_movements_compared"] = checked
    reported_closing, = _totals_row(database, book, """
        SELECT max(reported_value) FROM ledgerflow.control_reported_metric
        WHERE workbook_id = ? AND lower(metric_name) = 'bank closing balance'
    """)
    report.check("independent_financial_totals", closing is not None and closing == reported_closing, "Bank closing balance differs from Summary.")
    total_groups, invalid = _totals_row(database, book, """
        SELECT count(*), count(*) FILTER (WHERE allocated IS DISTINCT FROM expected OR wrong_direction > 0)
        FROM (
            SELECT a.bank_transaction_id, sum(a.allocated_amount) AS allocated,
                max(coalesce(b.deposit, b.withdrawal)) AS expected,
                count(*) FILTER (WHERE (a.payout_id IS NOT NULL AND b.deposit IS NULL)
                OR (a.purchase_invoice_id IS NOT NULL AND b.withdrawal IS NULL)) AS wrong_direction
            FROM ledgerflow.recon_bank_allocation AS a
            JOIN ledgerflow.fact_bank_transaction AS b USING (workbook_id, bank_transaction_id)
            WHERE a.workbook_id = ? GROUP BY a.bank_transaction_id
        ) AS matched
    """)
    report.check("allocation_group_integrity", invalid == 0, "A reconciled bank movement has an invalid allocation amount or direction.")
    report.checks["verified_bank_groups"] = total_groups


def bank_allocation_inputs(database: duckdb.DuckDBPyConnection, workbook_id: UUID, digest: str,
                           cutoff: date) -> PreparedWorkbook:
    book = PreparedWorkbook(workbook_id, digest, cutoff)
    for table in ("fact_bank_transaction", "fact_aggregator_payout", "fact_purchase_invoice", "audit_data_issue"):
        cursor = database.execute(f"SELECT * FROM ledgerflow.{table} WHERE workbook_id = ?", [workbook_id])
        headings = tuple(col[0] for col in cursor.description)
        book.tables[table] = [dict(zip(headings, row, strict=True)) for row in cursor.fetchall()]
    return book


def _check_allocation_coverage(database: duckdb.DuckDBPyConnection, report: IntegrityReport, cutoff: date) -> None:
    book = bank_allocation_inputs(database, report.workbook_id, report.sha256, cutoff)
    expected, _ = propose_verified_allocations(book)
    observed = database.execute("""
        SELECT bank_transaction_id, payout_id, purchase_invoice_id, allocated_amount, match_method
        FROM ledgerflow.recon_bank_allocation WHERE workbook_id = ?
    """, [report.workbook_id]).fetchall()
    keys = ("bank_transaction_id", "payout_id", "purchase_invoice_id", "allocated_amount", "match_method")
    report.check("allocation_coverage", set(observed) == {tuple(row[key] for key in keys) for row in expected},
                 "Persisted bank links differ from the documented reference, date, and exact-amount rules.")


def _check_audit_coverage(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet],
                          findings: list[dict]) -> None:
    recorded = {(name, row, code): (status, note) for name, row, code, status, note in database.execute("""
        SELECT r.sheet_name, r.excel_row, i.issue_code, i.status, i.resolution_note
        FROM ledgerflow.audit_data_issue AS i JOIN ledgerflow.raw_source_row AS r USING (workbook_id, source_row_id)
        WHERE i.workbook_id = ?
    """, [report.workbook_id]).fetchall()}
    for item in findings:
        for row in item["source_rows"]:
            key = item["worksheet"], row, item["code"]
            report.check("audit_issue_coverage", key in recorded, f"Workbook audit evidence is missing for {key[0]} row {row}.")
    plan = plan_remediation(sheets, findings)
    reviewed = any(note and REVIEW_VERSION in note for _, note in recorded.values())
    for decision in plan.review:
        key = decision.worksheet, decision.row, decision.issue_code
        expected = (decision.status, decision.note()) if reviewed else ("open", None)
        report.check("remediation_issue_state", recorded.get(key) == expected,
                     f"Review state or supporting evidence differs for {decision.worksheet} row {decision.row}.")
    _check_remediation_fields(database, report, sheets, plan, reviewed)


def _check_remediation_fields(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet],
                              plan: RemediationPlan, reviewed: bool) -> None:
    movement, = sections(sheets[BANK], RESTAURANT_LAYOUT[BANK])
    bank_references = {row.number: value(movement, row, "Ref no") for row in movement.records}
    purchases = {row: (date, reference) for row, date, reference in database.execute("""
        SELECT s.excel_row, p.invoice_date, p.payment_ref FROM ledgerflow.fact_purchase_invoice AS p
        JOIN ledgerflow.raw_source_row AS s USING (workbook_id, source_row_id)
        WHERE p.workbook_id = ? AND s.sheet_name = 'Purchase invoices'
    """, [report.workbook_id]).fetchall()}
    for decision in plan.review:
        if decision.group == "ambiguous_invoice_dates":
            expected = plan.dates.get(decision.row) if reviewed else None
            observed = purchases.get(decision.row)
            report.check("remediation_normalized_fields", observed is not None and observed[0] == expected,
                         f"Normalized invoice date lacks matching review evidence at Excel row {decision.row}.")
        if decision.group == "missing_vendor_references":
            bank_row = plan.payment_references.get(decision.row) if reviewed else None
            expected = bank_references[bank_row].strip() if bank_row else None
            observed = purchases.get(decision.row)
            report.check("remediation_normalized_fields", observed is not None and observed[1] == expected,
                         f"Normalized payment reference lacks matching review evidence at Excel row {decision.row}.")
    _check_remediated_locations(database, report, plan, reviewed)


def _check_remediated_locations(database: duckdb.DuckDBPyConnection, report: IntegrityReport,
                                plan: RemediationPlan, reviewed: bool) -> None:
    aliases = {(scope, key): (sheet, row) for scope, key, sheet, row in database.execute("""
        SELECT a.source_scope, a.alias_key, m.sheet_name, m.excel_row FROM ledgerflow.dim_location_alias AS a
        JOIN ledgerflow.dim_location AS l USING (workbook_id, location_id)
        JOIN ledgerflow.raw_source_row AS m ON m.workbook_id = l.workbook_id AND m.source_row_id = l.source_row_id
        WHERE a.workbook_id = ? AND a.source_scope IN ('Petty cash.Outlet', 'Cash-UPI variance.Outlet')
    """, [report.workbook_id]).fetchall()}
    planned_aliases = {(f"{sheet}.Outlet", name_key(change.alias_label)): (OUTLETS, change.master_row)
                       for (sheet, _), change in plan.locations.items()}
    if reviewed:
        report.check("remediation_alias_evidence", all(aliases.get(key) == expected for key, expected in planned_aliases.items()),
                     "One or more reviewed aliases do not match their evidenced outlet master rows.")
    else:
        report.check("remediation_alias_evidence", not (aliases.keys() & planned_aliases.keys()),
                     "A reviewed outlet alias exists without its remediation decision.")
    for sheet, table in ((PETTY, "fact_petty_cash"), (VARIANCE, "fact_cash_upi_variance")):
        linked = {row: (master_sheet, master_row) for row, master_sheet, master_row in database.execute(f"""
            SELECT s.excel_row, m.sheet_name, m.excel_row FROM ledgerflow.{table} AS f
            JOIN ledgerflow.raw_source_row AS s USING (workbook_id, source_row_id)
            LEFT JOIN ledgerflow.dim_location AS l USING (workbook_id, location_id)
            LEFT JOIN ledgerflow.raw_source_row AS m ON m.workbook_id = l.workbook_id AND m.source_row_id = l.source_row_id
            WHERE f.workbook_id = ? AND s.sheet_name = ?
        """, [report.workbook_id, sheet]).fetchall()}
        for decision in plan.review:
            if decision.group != "unmatched_locations" or decision.worksheet != sheet:
                continue
            change = plan.locations.get((sheet, decision.row)) if reviewed else None
            expected = (OUTLETS, change.master_row) if change else (None, None)
            report.check("remediation_normalized_fields", linked.get(decision.row) == expected,
                         f"Normalized outlet lacks matching review evidence at {sheet} row {decision.row}.")


def _open_items(database: duckdb.DuckDBPyConnection, report: IntegrityReport) -> None:
    rows = database.execute("""
        SELECT issue_code, count(*) FROM ledgerflow.audit_data_issue
        WHERE workbook_id = ? AND status = 'open' GROUP BY issue_code ORDER BY issue_code
    """, [report.workbook_id]).fetchall()
    report.open_items = dict(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    report = verify_database(args.workbook, args.database)
    print(json.dumps({"passed": not report.failures, **asdict(report)}, default=str, indent=2))
    if report.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
