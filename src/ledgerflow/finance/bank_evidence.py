"""Bank movements connected through reviewed allocations."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal
from uuid import UUID

from ledgerflow.finance.common import FinanceData, SourceRef


@dataclass(frozen=True)
class BankLink:
    movement_id: UUID
    posting_date: date
    value_date: date | None
    bank_reference: str | None
    narration: str | None
    movement_amount: Decimal | None
    allocated_amount: Decimal
    allocation_balanced: bool
    source: SourceRef


def reviewed_allocations(data: FinanceData, kind: Literal["payout", "purchase_invoice"]) -> dict[UUID, tuple[BankLink, ...]]:
    if kind not in ("payout", "purchase_invoice"):
        raise ValueError("Choose payout or purchase_invoice allocations.")
    document = f"{kind}_id"
    direction = "deposit" if kind == "payout" else "withdrawal"
    rows = data.query(f"""
        WITH scope AS (SELECT ?::UUID AS workbook_id), totals AS (
            SELECT workbook_id, bank_transaction_id, sum(allocated_amount) AS amount,
                   count(payout_id) AS payout_links, count(purchase_invoice_id) AS purchase_invoice_links,
                   count(*) AS total_links
            FROM ledgerflow.recon_bank_allocation WHERE workbook_id = (SELECT workbook_id FROM scope)
            GROUP BY workbook_id, bank_transaction_id
        )
        SELECT a.{document}, b.bank_transaction_id, b.transaction_date, b.value_date, b.bank_reference, b.narration,
               b.{direction}, a.allocated_amount,
               coalesce(t.amount = b.{direction} AND t.{kind}_links = t.total_links, false), r.sheet_name, r.excel_row
        FROM ledgerflow.recon_bank_allocation a
        JOIN ledgerflow.fact_bank_transaction b ON b.workbook_id = a.workbook_id AND b.bank_transaction_id = a.bank_transaction_id
        JOIN totals t ON t.workbook_id = a.workbook_id AND t.bank_transaction_id = a.bank_transaction_id
        JOIN ledgerflow.raw_source_row r ON r.workbook_id = b.workbook_id AND r.source_row_id = b.source_row_id
        WHERE a.workbook_id = (SELECT workbook_id FROM scope) AND a.{document} IS NOT NULL
        ORDER BY r.excel_row
    """)
    result = {}
    for key, *fields, sheet, row in rows:
        result.setdefault(key, []).append(BankLink(*fields, SourceRef(sheet, row)))
    return {key: tuple(links) for key, links in result.items()}
