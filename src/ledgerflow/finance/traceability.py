"""Resolve finance evidence citations to scoped, immutable workbook source rows."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import json
from uuid import UUID

from openpyxl.utils import column_index_from_string, get_column_letter

from ledgerflow.finance.common import FinanceData, Report, SourceRef, evidence


@dataclass(frozen=True)
class SourceWorkbook:
    workbook_id: UUID
    file_name: str
    sha256: str
    reporting_date: date


@dataclass(frozen=True)
class CellEvidence:
    address: str
    excel_type: str
    value: object
    formula: object
    cached_value: object
    number_format: str | None


@dataclass(frozen=True)
class AuditEvidence:
    issue_code: str
    classification: str
    severity: str
    status: str
    explanation: str
    resolution_note: str | None
    cell_address: str | None


@dataclass(frozen=True)
class RowEvidence:
    source: SourceRef
    source_row_id: UUID
    role: str
    cells: tuple[CellEvidence, ...]
    review: tuple[AuditEvidence, ...]


@dataclass(frozen=True)
class FinancialTrace:
    workbook: SourceWorkbook
    rows: tuple[RowEvidence, ...]
    missing: tuple[SourceRef, ...]


def _address(source: SourceRef, column: str) -> str:
    sheet = source.worksheet.replace("'", "''")
    return f"'{sheet}'!{column}{source.row}"


def _cells(source: SourceRef, raw: str) -> tuple[CellEvidence, ...]:
    values = json.loads(raw, parse_float=Decimal)
    return tuple(CellEvidence(_address(source, column), item["type"], item.get("value"), item.get("formula"),
                              item.get("cached"), item.get("number_format"))
                 for column, item in sorted(values.items(), key=lambda entry: column_index_from_string(entry[0])))


def trace_sources(data: FinanceData, refs: Iterable[SourceRef]) -> FinancialTrace:
    requested = tuple(refs)
    if any(not ref.worksheet.strip() or type(ref.row) is not int or ref.row < 1 for ref in requested):
        raise ValueError("Trace citations require a worksheet and a positive Excel row number.")
    citations = evidence(requested)
    name, digest = data.query("SELECT file_name, sha256 FROM ledgerflow.raw_workbook WHERE workbook_id = ?")[0]
    workbook = SourceWorkbook(data.workbook_id, name, digest, data.reporting_date)
    if not citations:
        return FinancialTrace(workbook, (), ())
    records = data.query("""
        WITH selected_workbook AS (SELECT ?::UUID AS workbook_id), requested AS (
            SELECT unnest(?::VARCHAR[]) AS sheet_name, unnest(?::BIGINT[]) AS excel_row
        )
        SELECT r.sheet_name, r.excel_row, r.source_row_id, r.row_role, r.cells,
               i.issue_code, i.classification, i.severity, i.status, i.explanation, i.resolution_note, i.source_column
        FROM requested q JOIN ledgerflow.raw_source_row r
          ON r.workbook_id = (SELECT workbook_id FROM selected_workbook)
          AND r.sheet_name = q.sheet_name AND r.excel_row = q.excel_row
        LEFT JOIN ledgerflow.audit_data_issue i ON (r.workbook_id, r.source_row_id) = (i.workbook_id, i.source_row_id)
        ORDER BY r.sheet_name, r.excel_row, i.issue_code, i.issue_key
    """, [[ref.worksheet for ref in citations], [ref.row for ref in citations]])
    sources, audit = {}, defaultdict(list)
    for sheet, row, row_id, role, cells, code, classification, severity, status, explanation, note, column in records:
        ref = SourceRef(sheet, row)
        if ref not in sources:
            sources[ref] = row_id, role, _cells(ref, cells)
        if code is not None:
            address = _address(ref, get_column_letter(column)) if column is not None else None
            audit[ref].append(AuditEvidence(code, classification, severity, status, explanation, note, address))
    return FinancialTrace(workbook, tuple(RowEvidence(ref, *sources[ref], tuple(audit[ref])) for ref in citations if ref in sources),
                          tuple(ref for ref in citations if ref not in sources))


def trace_report(data: FinanceData, report: Report) -> FinancialTrace:
    if report.workbook_id != data.workbook_id:
        raise ValueError("Open the report's workbook snapshot to trace its source rows.")
    return trace_sources(data, report.source_evidence)


def missing_sources(data: FinanceData, refs: Iterable[SourceRef]) -> tuple[SourceRef, ...]:
    """Check citation coordinates without reading original cells or audit text."""
    citations = evidence(refs)
    if not citations:
        return ()
    missing = data.query("""
        WITH selected_workbook AS (SELECT ?::UUID AS workbook_id), requested AS (
            SELECT unnest(?::VARCHAR[]) AS sheet_name, unnest(?::BIGINT[]) AS excel_row
        )
        SELECT q.sheet_name, q.excel_row FROM requested q
        WHERE NOT EXISTS (
            SELECT 1 FROM ledgerflow.raw_source_row r
            WHERE r.workbook_id = (SELECT workbook_id FROM selected_workbook)
              AND r.sheet_name = q.sheet_name AND r.excel_row = q.excel_row
        )
        ORDER BY q.sheet_name, q.excel_row
    """, [[ref.worksheet for ref in citations], [ref.row for ref in citations]])
    return tuple(SourceRef(sheet, row) for sheet, row in missing)
