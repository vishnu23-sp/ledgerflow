"""Review and optionally apply the Task 1.10 evidence rules to one snapshot."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

import duckdb

from ledgerflow.db import open_database
from ledgerflow.db.verify import IntegrityReport, bank_allocation_inputs, verify_snapshot
from ledgerflow.ingestion.explore import Sheet, read_workbook, sections
from ledgerflow.ingestion.load import _insert_batch
from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT
from ledgerflow.ingestion.quality import name_key, value
from ledgerflow.ingestion.remediation_rules import (
    BANK, GROUPS, OUTLETS, PETTY, PURCHASE, REVIEW_VERSION, VARIANCE, RemediationPlan, plan_remediation,
)
from ledgerflow.ingestion.restaurant_checks import audit_restaurant
from ledgerflow.ingestion.validation import propose_verified_allocations


LOCATION_TABLES = {PETTY: "fact_petty_cash", VARIANCE: "fact_cash_upi_variance"}
ALLOCATION_KEYS = ("bank_transaction_id", "payout_id", "purchase_invoice_id", "allocated_amount", "match_method")


def remediate_workbook(workbook_path: Path, database_path: Path, *, apply: bool = False) -> dict:
    blob = workbook_path.read_bytes()
    digest = sha256(blob).hexdigest()
    sheets = read_workbook(blob)
    findings = audit_restaurant(sheets)["findings"]
    plan = plan_remediation(sheets, findings)
    with open_database(database_path, read_only=not apply) as database:
        if apply:
            database.execute("BEGIN TRANSACTION")
        try:
            before = verify_snapshot(database, sheets, digest, findings)
            if before.failures:
                raise ValueError(f"Snapshot failed {len(before.failures)} baseline integrity checks.")
            reviewed = database.execute("""
                SELECT count(*) FROM ledgerflow.audit_data_issue
                WHERE workbook_id = ? AND contains(resolution_note, ?)
            """, [before.workbook_id, REVIEW_VERSION]).fetchone()[0] > 0
            after = before
            if apply and not reviewed and plan.review:
                _apply_plan(database, before, sheets, plan)
                after = verify_snapshot(database, sheets, digest, findings)
                _verify_change_scope(before, after)
            if sha256(workbook_path.read_bytes()).hexdigest() != digest:
                raise ValueError("The workbook changed during remediation.")
            if apply:
                database.execute("COMMIT")
        except Exception:
            if apply:
                database.execute("ROLLBACK")
            raise
    applied = apply and not reviewed and bool(plan.review)
    return {
        "status": "applied" if applied else "already_reviewed" if reviewed else "preview" if not apply else "no_findings",
        "workbook_id": str(before.workbook_id),
        "source_sha256": digest,
        "issue_comparison": _comparison(plan, reviewed, applied),
        "database_counts_before": before.table_counts,
        "database_counts_after": after.table_counts,
        "financial_totals_unchanged": before.financial_totals == after.financial_totals,
        "financial_totals": after.financial_totals,
        "post_verification_checks": after.checks,
        "review": [asdict(item) for item in plan.review],
    }


def _apply_plan(database: duckdb.DuckDBPyConnection, report: IntegrityReport, sheets: dict[str, Sheet],
                plan: RemediationPlan) -> None:
    book = report.workbook_id
    source_ids = {(sheet, row): key for sheet, row, key in database.execute("""
        SELECT sheet_name, excel_row, source_row_id FROM ledgerflow.raw_source_row WHERE workbook_id = ?
    """, [book]).fetchall()}
    for row, date in plan.dates.items():
        _update_fact(database, book, "fact_purchase_invoice", "invoice_date", source_ids[PURCHASE, row], date)
    bank, = sections(sheets[BANK], RESTAURANT_LAYOUT[BANK])
    references = {row.number: value(bank, row, "Ref no") for row in bank.records}
    for row, movement in plan.payment_references.items():
        _update_fact(database, book, "fact_purchase_invoice", "payment_ref", source_ids[PURCHASE, row], references[movement].strip())
    _apply_locations(database, book, plan, source_ids)
    _apply_allocations(database, report, plan, source_ids)
    for decision in plan.review:
        count = database.execute("""
            UPDATE ledgerflow.audit_data_issue SET status = ?, resolution_note = ?
            WHERE workbook_id = ? AND source_row_id = ? AND issue_code = ? AND status = 'open'
        """, [decision.status, decision.note(), book, source_ids[decision.worksheet, decision.row], decision.issue_code]).fetchone()
        if count != (1,):
            raise ValueError(f"Expected one open issue for {decision.worksheet} row {decision.row}.")


def _update_fact(database: duckdb.DuckDBPyConnection, book: UUID, table: str, column: str, source: UUID, new_value: object) -> None:
    # RETURNING causes DuckDB to rewrite referenced invoice rows and recheck their keys.
    count = database.execute(f"""
        UPDATE ledgerflow.{table} SET {column} = ?
        WHERE workbook_id = ? AND source_row_id = ? AND {column} IS NULL
    """, [new_value, book, source]).fetchone()
    if count != (1,):
        raise ValueError(f"Expected exactly one empty normalized field for {table}.{column}.")


def _apply_locations(database: duckdb.DuckDBPyConnection, book: UUID, plan: RemediationPlan,
                     source_ids: dict[tuple[str, int], UUID]) -> None:
    master = {source: location for source, location in database.execute("""
        SELECT source_row_id, location_id FROM ledgerflow.dim_location WHERE workbook_id = ?
    """, [book]).fetchall()}
    aliases = {}
    for (sheet, row), change in plan.locations.items():
        source = source_ids[sheet, row]
        location = master[source_ids[OUTLETS, change.master_row]]
        _update_fact(database, book, LOCATION_TABLES[sheet], "location_id", source, location)
        key = f"{sheet}.Outlet", name_key(change.alias_label)
        if key not in aliases:
            aliases[key] = {"workbook_id": book, "location_id": location, "source_row_id": source,
                            "source_scope": key[0], "alias_key": key[1], "alias_label": change.alias_label,
                            "review_note": f"{REVIEW_VERSION} | {change.method}. See the source row's audit resolution."}
    _insert_batch(database, "dim_location_alias", list(aliases.values()))


def _apply_allocations(database: duckdb.DuckDBPyConnection, report: IntegrityReport, plan: RemediationPlan,
                       source_ids: dict[tuple[str, int], UUID]) -> None:
    book = report.workbook_id
    cutoff, = database.execute("SELECT reporting_date FROM ledgerflow.raw_workbook WHERE workbook_id = ?", [book]).fetchone()
    inputs = bank_allocation_inputs(database, book, report.sha256, cutoff)
    proposed, _ = propose_verified_allocations(inputs)
    existing = set(database.execute("""
        SELECT bank_transaction_id, payout_id, purchase_invoice_id, allocated_amount, match_method
        FROM ledgerflow.recon_bank_allocation WHERE workbook_id = ?
    """, [book]).fetchall())
    by_identity = {tuple(item[name] for name in ALLOCATION_KEYS): item for item in proposed}
    if not existing <= by_identity.keys():
        raise ValueError("Remediation would change an existing verified bank allocation.")
    added = [item for key, item in by_identity.items() if key not in existing]
    expected_banks = {source_ids[BANK, row] for row in plan.payment_references.values()}
    expected_invoices = {source_ids[PURCHASE, row] for row in plan.payment_references}
    bank_sources = {item["bank_transaction_id"]: item["source_row_id"] for item in inputs.rows("fact_bank_transaction")}
    invoice_sources = {item["purchase_invoice_id"]: item["source_row_id"] for item in inputs.rows("fact_purchase_invoice")}
    if {bank_sources[item["bank_transaction_id"]] for item in added} != expected_banks:
        raise ValueError("New bank allocations do not match the independently evidenced bank groups.")
    if not expected_invoices <= {invoice_sources.get(item["purchase_invoice_id"]) for item in added}:
        raise ValueError("At least one remediated payment reference has no verified allocation.")
    _insert_batch(database, "recon_bank_allocation", added)


def _verify_change_scope(before: IntegrityReport, after: IntegrityReport) -> None:
    if after.failures or before.financial_totals != after.financial_totals:
        raise ValueError(f"Post-remediation verification failed {len(after.failures)} checks or changed financial totals.")
    for table, count in before.table_counts.items():
        updated = after.table_counts[table]
        if table in {"dim_location_alias", "recon_bank_allocation"}:
            if updated < count:
                raise ValueError(f"Existing {table} entries were removed.")
        elif count != updated:
            raise ValueError(f"Remediation changed the row count in {table}.")


def _comparison(plan: RemediationPlan, already_reviewed: bool, applied: bool) -> dict:
    result = {}
    for group in GROUPS:
        outcomes = Counter(item.disposition for item in plan.review if item.group == group)
        original = sum(outcomes.values())
        open_after = outcomes["unresolved"] + outcomes["partially_resolved"]
        result[group] = {"original_flagged": original, "open_at_start": open_after if already_reviewed else original,
                         "open_at_end": open_after if already_reviewed or applied else original,
                         "resolved": outcomes["resolved"], "partially_resolved": outcomes["partially_resolved"],
                         "unresolved": outcomes["unresolved"], "valid_business_exception": outcomes["valid_business_exception"]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--apply", action="store_true", help="Commit verified changes after the read-only review rules run.")
    args = parser.parse_args()
    try:
        report = remediate_workbook(args.workbook, args.database, apply=args.apply)
    except duckdb.Error as error:
        parser.exit(1, f"DuckDB remediation failed ({type(error).__name__}). Any partial changes were rolled back.\n")
    print(json.dumps(report, default=str, indent=2))


if __name__ == "__main__":
    main()
