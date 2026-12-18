"""Read and profile XLSX workbooks without writing to the source."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


SUMMARY_MARKERS = frozenset({"total", "grand total", "subtotal", "opening balance", "closing balance"})


@dataclass(frozen=True)
class Cell:
    value: Any
    kind: str
    number_format: str | None = None
    cached: Any = None

    @property
    def effective_value(self) -> Any:
        return self.cached if self.kind == "f" else self.value


EMPTY_CELL = Cell(None, "blank")


@dataclass(frozen=True)
class Row:
    number: int
    cells: tuple[Cell, ...]

    def cell(self, column: int) -> Cell:
        return self.cells[column - 1] if column <= len(self.cells) else EMPTY_CELL

    @property
    def populated(self) -> bool:
        return any(cell.value is not None for cell in self.cells)


@dataclass(frozen=True)
class Sheet:
    name: str
    rows: tuple[Row, ...]
    declared_rows: int | None
    declared_columns: int | None


@dataclass(frozen=True)
class SectionSpec:
    header: int
    end: int | None = None
    name: str = "records"
    keys: tuple[tuple[str, ...], ...] = ()
    summary_label_columns: tuple[int, ...] = (1,)


@dataclass(frozen=True)
class Section:
    spec: SectionSpec
    headings: tuple[str, ...]
    records: tuple[Row, ...]
    summary_rows: tuple[Row, ...]

    def field(self, row: Row, heading: str) -> Cell:
        return row.cell(self.headings.index(heading) + 1)


def read_workbook(path: Path | bytes) -> dict[str, Sheet]:
    """Read cell types, formula text, and saved formula values in one paired scan."""
    with ExitStack() as stack:
        if isinstance(path, bytes):
            source = stack.enter_context(BytesIO(path))
            values = stack.enter_context(BytesIO(path))
        else:
            source = stack.enter_context(path.open("rb"))
            values = stack.enter_context(path.open("rb"))
        workbook = load_workbook(source, read_only=True, data_only=False)
        try:
            cached = load_workbook(values, read_only=True, data_only=True)
            try:
                return {
                    worksheet.title: _read_sheet(worksheet, cached[worksheet.title])
                    for worksheet in workbook.worksheets
                }
            finally:
                cached.close()
        finally:
            workbook.close()


def _read_sheet(worksheet: Any, cached: Any) -> Sheet:
    declared_rows, declared_columns = worksheet.max_row, worksheet.max_column
    worksheet.reset_dimensions()
    cached.reset_dimensions()
    rows = []
    for number, (raw, computed) in enumerate(zip(worksheet.rows, cached.rows, strict=True), 1):
        cells = tuple(
            Cell(cell.value, cell.data_type, cell.number_format, saved.value if cell.data_type == "f" else None)
            if cell.value is not None else EMPTY_CELL
            for cell, saved in zip(raw, computed, strict=True)
        )
        rows.append(Row(number, cells))
    return Sheet(worksheet.title, tuple(rows), declared_rows, declared_columns)


def _infer_header(sheet: Sheet) -> tuple[SectionSpec, ...]:
    for row in sheet.rows[:30]:
        labels = [cell.value for cell in row.cells if cell.value is not None]
        if len(labels) >= 2 and all(isinstance(label, str) for label in labels):
            if all(cell.kind != "f" for cell in row.cells) and len(set(labels)) == len(labels):
                return (SectionSpec(row.number),)
    return ()


def _summary_row(row: Row, label_columns: tuple[int, ...]) -> bool:
    values = (row.cell(column).value for column in label_columns)
    return any(isinstance(value, str) and value.strip().casefold() in SUMMARY_MARKERS for value in values)


def sections(sheet: Sheet, specs: tuple[SectionSpec, ...] | None = None) -> tuple[Section, ...]:
    """Extract configured sections, or infer a first header for an unknown sheet."""
    specs = _infer_header(sheet) if specs is None else specs
    result = []
    for spec in specs:
        last = spec.end if spec.end is not None else len(sheet.rows)
        if not 1 <= spec.header <= last <= len(sheet.rows):
            raise ValueError(f"Invalid section range in {sheet.name!r}: {spec.header}–{last}")
        header = sheet.rows[spec.header - 1]
        body = [row for row in sheet.rows[spec.header:last] if row.populated]
        width = max(_used_width(row) for row in (header, *body))
        headings = []
        for index in range(1, width + 1):
            value = header.cell(index).value
            letter = get_column_letter(index)
            label = str(value).strip() if value is not None else ""
            label = label or f"Column {letter}"
            while label in headings:
                label = f"{label} [{letter}]"
            headings.append(label)
        totals = tuple(row for row in body if _summary_row(row, spec.summary_label_columns))
        total_numbers = {row.number for row in totals}
        records = tuple(row for row in body if row.number not in total_numbers)
        result.append(Section(spec, tuple(headings), records, totals))
    return tuple(result)


def _used_width(row: Row) -> int:
    return max((column for column, cell in enumerate(row.cells, 1) if cell.value is not None), default=0)


def _missing(value: Any) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def _duplicates(counts: Counter) -> dict[str, int]:
    return {"groups": sum(count > 1 for count in counts.values()), "excess_rows": sum(count - 1 for count in counts.values())}


def row_signature(row: Row, width: int) -> tuple[tuple[str, str], ...]:
    return tuple((row.cell(i).kind, str(row.cell(i).value)) for i in range(1, width + 1))


def _profile_section(section: Section) -> dict[str, Any]:
    records = section.records
    width = len(section.headings)
    columns = []
    for index, name in enumerate(section.headings, 1):
        cells = [row.cell(index) for row in records]
        types = Counter(cell.kind for cell in cells if not _missing(cell.value))
        columns.append({
            "name": name,
            "column": get_column_letter(index),
            "types": dict(types),
            "missing": sum(_missing(cell.value) for cell in cells),
            "mixed_types": len(types) > 1,
            "formulas_without_saved_value": sum(cell.kind == "f" and cell.cached is None for cell in cells),
        })
    duplicates = Counter(row_signature(row, width) for row in records)
    keys = []
    for candidate in section.spec.keys:
        values = [tuple(section.field(row, field).effective_value for field in candidate) for row in records]
        present = [value for value in values if all(not _missing(part) for part in value)]
        counts = Counter(present)
        keys.append({"columns": list(candidate), "missing_rows": len(values) - len(present), **_duplicates(counts)})
    return {
        "name": section.spec.name,
        "header_row": section.spec.header,
        "end_row": section.spec.end,
        "record_count": len(records),
        "summary_rows": [row.number for row in section.summary_rows],
        "columns": columns,
        "exact_duplicates": _duplicates(duplicates),
        "candidate_keys": keys,
    }


def explore(sheets: dict[str, Sheet], layout: dict[str, tuple[SectionSpec, ...]] | None = None) -> dict[str, Any]:
    """Return JSON-compatible counts and headings without transaction values."""
    layout = layout or {}
    report = []
    for sheet in sheets.values():
        populated = [row for row in sheet.rows if row.populated]
        last = populated[-1].number if populated else 0
        width = max((_used_width(row) for row in populated), default=0)
        used_columns = {i for row in populated for i, cell in enumerate(row.cells, 1) if cell.value is not None}
        formulas = [cell for row in populated for cell in row.cells if cell.kind == "f"]
        report.append({
            "worksheet": sheet.name,
            "observed_dimensions": [last, width],
            "declared_dimensions": [sheet.declared_rows, sheet.declared_columns],
            "populated_rows": len(populated),
            "empty_rows_within_extent": [row.number for row in sheet.rows[:last] if not row.populated],
            "empty_columns_within_extent": [get_column_letter(i) for i in range(1, width + 1) if i not in used_columns],
            "formulas": len(formulas),
            "formulas_with_saved_values": sum(cell.cached is not None for cell in formulas),
            "sections": [_profile_section(section) for section in sections(sheet, layout.get(sheet.name))],
        })
    return {"worksheets": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--layout", choices=("generic", "restaurant"), default="generic")
    args = parser.parse_args()
    from ledgerflow.ingestion.profile import RESTAURANT_LAYOUT

    layout = RESTAURANT_LAYOUT if args.layout == "restaurant" else None
    print(json.dumps(explore(read_workbook(args.workbook), layout), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
