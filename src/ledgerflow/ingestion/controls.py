"""Map reported workbook controls separately from transaction facts."""

import calendar
from datetime import date, datetime

from ledgerflow.ingestion.explore import Row, Section
from ledgerflow.ingestion.normalize import PreparedWorkbook, fixed_decimal
from ledgerflow.ingestion.quality import check_date, identifier, missing, value


def add_controls(book: PreparedWorkbook, layout: dict[str, tuple[Section, ...]]) -> None:
    for block in layout["Summary"]:
        if block.spec.name.startswith("net sales"):
            _monthly_sales(book, block)
        elif block.spec.name == "purchases by location":
            _reported_section(book, "Summary", block, 2, "purchases")
        elif block.spec.name == "open balances":
            for row in block.records:
                _control(book, "Summary", row, 2, row.cell(1).effective_value, None, as_of=book.reporting_date)
    aging, = layout["Vendor payables"]
    _reported_section(book, "Vendor payables", aging, 5, "vendor payables", as_of=book.reporting_date)

    accounts, = layout["Bank accounts"]
    for column, heading in enumerate(accounts.headings, 1):
        if heading.startswith("Opening balance "):
            opening_date = check_date(heading.removeprefix("Opening balance "))[1]
            for row in accounts.records:
                if not missing(row.cell(column).effective_value):
                    _control(book, "Bank accounts", row, column, "account opening balance",
                             value(accounts, row, "Account"), as_of=opening_date)
    bank, = layout["Bank statement"]
    balance_column = bank.headings.index("Balance") + 1
    for row in bank.summary_rows:
        label = identifier(value(bank, row, "Narration"))
        if label in {"opening balance", "closing balance"}:
            bank_date = check_date(value(bank, row, "Txn date"))[1]
            _control(book, "Bank statement", row, balance_column, f"statement {label}", None, as_of=bank_date)


def _monthly_sales(book: PreparedWorkbook, block: Section) -> None:
    periods = {}
    for column, heading in enumerate(block.headings[1:], 2):
        if heading.casefold() != "total":
            start = datetime.strptime(heading, "%b-%Y").date()
            periods[column] = (start, start.replace(day=calendar.monthrange(start.year, start.month)[1]))
    for row in (*block.records, *block.summary_rows):
        for column, heading in enumerate(block.headings[1:], 2):
            period = periods.get(column)
            if heading.casefold() == "total" and periods:
                period = min(start for start, _ in periods.values()), max(end for _, end in periods.values())
            _control(book, "Summary", row, column, block.spec.name, row.cell(1).effective_value, period=period)


def _reported_section(book: PreparedWorkbook, sheet: str, block: Section, start: int, prefix: str,
                      *, as_of: date | None = None) -> None:
    for row in (*block.records, *block.summary_rows):
        for column, heading in enumerate(block.headings[start - 1:], start):
            unit = "count" if heading in {"Invoices", "No. of bills"} else "currency"
            _control(book, sheet, row, column, f"{prefix} {heading.casefold()}", row.cell(1).effective_value,
                     as_of=as_of, unit=unit)


def _control(book: PreparedWorkbook, sheet: str, row: Row, column: int, metric: str, scope: str | None,
             *, as_of: date | None = None, period: tuple[date, date] | None = None, unit: str = "currency") -> None:
    source = book.source_ids[sheet, row.number]
    amount = fixed_decimal(row.cell(column).effective_value)
    if amount is None or (unit == "count" and amount != amount.to_integral_value()):
        book.issue(source, "unusable_control_value", "A reported control could not be stored exactly.", column=column)
        return
    book.add("control_reported_metric", source_row_id=source, source_column=column, metric_name=metric,
             scope_label=scope, period_start=period[0] if period else None, period_end=period[1] if period else None,
             as_of_date=as_of, unit=unit, reported_value=amount)
