from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.ingestion.explore import Cell, Row, Section, SectionSpec, Sheet
from ledgerflow.ingestion.normalization_profile import TABLES
from ledgerflow.ingestion.normalize import PreparedWorkbook, _capture_raw
from ledgerflow.ingestion.validation import ValidationError, _source_inventory, _verify_source_values, propose_verified_allocations


DAY = date(2026, 11, 30)


def add_bank(book, ref, narration, *, credit=None, debit=None):
    key = uuid4()
    book.add("fact_bank_transaction", bank_transaction_id=key, bank_reference=ref, narration=narration,
             deposit=credit, withdrawal=debit, transaction_date=DAY, value_date=DAY)
    return key


def add_purchase(book, reference, amount, day=DAY):
    book.add("fact_purchase_invoice", purchase_invoice_id=uuid4(), source_row_id=uuid4(), payment_ref=reference,
             amount_paid=amount, invoice_date=day)


def add_payout(book, ref, amount, day=DAY):
    book.add("fact_aggregator_payout", payout_id=uuid4(), source_row_id=uuid4(), utr=ref,
             amount_received=amount, reported_payout_date=day)


def test_bank_allocations_match_exact_tokens_and_grouped_amounts():
    book = PreparedWorkbook(uuid4(), "a" * 64, DAY)
    add_bank(book, "Other", "NET REF1234", credit=Decimal("12.00"))
    matched_credit = add_bank(book, "Deposit", "NET REF123", credit=Decimal("12.00"))
    debit = add_bank(book, "Paid-1", "NEFT", debit=Decimal("100.00"))
    add_bank(book, "Paid-2", "NEFT", debit=Decimal("1.00"))
    add_payout(book, "REF123", Decimal("12.00"))
    add_payout(book, None, None)
    add_purchase(book, "Paid-1", Decimal("60.00"))
    add_purchase(book, "Paid-1", Decimal("40.00"), day=None)
    add_purchase(book, "Paid-2", Decimal("0.99"))
    links, issues = propose_verified_allocations(book)
    assert [(row["bank_transaction_id"], row["allocated_amount"]) for row in links] == [
        (matched_credit, Decimal("12.00")), (debit, Decimal("60.00")), (debit, Decimal("40.00")),
    ]
    assert [item["issue_code"] for item in issues] == ["vendor_allocation_amount_differs"]
    assert book.rows("audit_data_issue") == []


def test_ambiguous_bank_credit_or_possible_advance_stays_open():
    book = PreparedWorkbook(uuid4(), "a" * 64, DAY)
    add_bank(book, "1", "NET REF123", credit=Decimal(12))
    add_bank(book, "2", "NET REF123", credit=Decimal(12))
    add_bank(book, "3", "Vendor", debit=Decimal(3))
    add_payout(book, "REF123", Decimal(12))
    add_purchase(book, "3", Decimal(3), day=date(2026, 12, 1))
    links, issues = propose_verified_allocations(book)
    assert links == []
    assert {row["issue_code"] for row in issues} == {"payout_allocation_not_unique", "vendor_debit_precedes_invoice"}


def test_source_amount_changes_and_missing_rows_are_blocked():
    book = PreparedWorkbook(uuid4(), "a" * 64, DAY)
    sheets, layout = {}, {}
    for spec in TABLES:
        headings = tuple(spec.fields.values())
        header = Row(1, tuple(Cell(heading, "s") for heading in headings))
        rows = ()
        if spec.table == "fact_purchase_invoice":
            rows = (Row(2, tuple(Cell(10 if target == "invoice_total" else None, "n") for target in spec.fields)),)
        sheets[spec.sheet] = Sheet(spec.sheet, (header, *rows), None, None)
        layout[spec.sheet] = (Section(SectionSpec(1), headings, rows, ()),)
    for required in ("Readme", "Summary", "Vendor payables"):
        sheets[required] = Sheet(required, (), None, None)
        layout[required] = ()
    book.add("raw_workbook", sha256=book.digest)
    _capture_raw(book, sheets, layout)
    source = book.source_ids["Purchase invoices", 2]
    registry, payloads = _source_inventory(book)
    with pytest.raises(ValidationError, match="unaccounted transaction records"):
        _verify_source_values(book, registry, payloads)
    entry = {key: None for spec in TABLES if spec.table == "fact_purchase_invoice" for key in spec.fields}
    entry["invoice_total"] = Decimal("10.01")
    book.add("fact_purchase_invoice", source_row_id=source, **entry)
    with pytest.raises(ValidationError, match="typed amount differs"):
        _verify_source_values(book, registry, payloads)
    book.rows("fact_purchase_invoice")[0]["invoice_total"] = Decimal("10.00")
    assert _verify_source_values(book, registry, payloads) == 1
