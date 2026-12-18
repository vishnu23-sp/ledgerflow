from datetime import date
from decimal import Decimal
import json
from uuid import uuid4

import pytest

from ledgerflow.ingestion.explore import Cell, Row, Section, SectionSpec, Sheet
from ledgerflow.ingestion.normalize import (
    PreparedWorkbook, _capture_raw, _convert, _map_table, _quarantine_duplicate_keys, fixed_decimal, normalize_workbook,
)
from ledgerflow.ingestion.normalization_profile import TableSpec


CUTOFF = date(2026, 11, 30)


@pytest.mark.parametrize(("raw", "expected"), [
    (0, Decimal("0.0000")), ("-0.125", Decimal("-0.1250")), ("12.34000", Decimal("12.3400")),
    (None, None), (True, None), ("10.12345", None), ("10000000000000000", None),
])
def test_fixed_point_preserves_amounts_and_rejects_loss(raw, expected):
    assert fixed_decimal(raw) == expected


def test_conversion_keeps_unknown_dates_and_tender_flags_distinct():
    assert _convert("invoice_date", "03/09/26", CUTOFF) == (None, "ambiguous_date")
    assert _convert("invoice_date", "23/09/26", CUTOFF) == (date(2026, 9, 23), None)
    assert _convert("invoice_date", "23/09/69", CUTOFF) == (None, "unverified_two_digit_year")
    assert _convert("amount_received", None, CUTOFF) == (None, None)
    assert _convert("amount_received", 0, CUTOFF) == (Decimal(0), None)
    assert _convert("bill_available", "No", CUTOFF) == (False, None)
    assert _convert("bill_available", "?", CUTOFF) == (None, "invalid_yes_no")


def test_raw_formula_cache_and_required_field_quarantine_are_traceable():
    rows = (
        Row(1, (Cell("Invoice", "s"), Cell("Amount", "s"))),
        Row(2, (Cell("INV1", "s"), Cell("=1-1", "f", "0.00", 0))),
        Row(3, (Cell("INV2", "s"), Cell("unusable", "s"))),
        Row(4, ()),
    )
    section = Section(SectionSpec(1), ("Invoice", "Amount"), rows[1:3], ())
    book = PreparedWorkbook(uuid4(), "a" * 64, CUTOFF)
    _capture_raw(book, {"Source": Sheet("Source", rows, None, None)}, {"Source": (section,)})
    _map_table(book, TableSpec("fact_purchase_invoice", "Source", "purchase_invoice_id",
                               {"vendor_invoice_no": "Invoice", "invoice_total": "Amount"}, frozenset({"invoice_total"})), section)
    assert [item["row_role"] for item in book.rows("raw_source_row")] == ["header", "detail", "detail", "blank"]
    assert json.loads(book.rows("raw_source_row")[1]["cells"])["B"] == {
        "type": "f", "formula": "=1-1", "cached": 0, "number_format": "0.00",
    }
    assert book.rows("fact_purchase_invoice")[0]["invoice_total"] == Decimal("0.0000")
    assert {item["source_row_id"] for item in book.rows("audit_data_issue")} == {book.source_ids["Source", 3]}


def test_duplicate_business_keys_keep_both_raw_records_for_review():
    book = PreparedWorkbook(uuid4(), "a" * 64, CUTOFF)
    for code in ("Vendor-1", "vendor-1", "Vendor-2"):
        book.add("dim_vendor", vendor_code=code, source_row_id=uuid4())
    _quarantine_duplicate_keys(book, "dim_vendor")
    assert [item["vendor_code"] for item in book.rows("dim_vendor")] == ["Vendor-2"]
    assert len(book.rows("audit_data_issue")) == 2


def test_missing_configured_workbook_is_an_explicit_failure():
    with pytest.raises(ValueError, match="Missing configured worksheets"):
        normalize_workbook({}, digest="a" * 64, filename="empty.xlsx")
