from collections import defaultdict
from datetime import date
from decimal import Decimal
import re
from uuid import uuid4

import pytest
from openpyxl import load_workbook

from ledgerflow.finance.aggregators import (
    AggregatorReconciliation, PayoutQuery, PayoutStatus, Settlement, SettlementComponents, classify_settlement,
)
from ledgerflow.finance.bank_evidence import BankLink
from ledgerflow.finance.common import DateRange, Dimension, SourceRef, month_period, open_finance
from test_finance_sales import DATABASE, WORKBOOK, dec


ZERO = Decimal(0)
CUTOFF = date(2026, 11, 30)


def make_settlement(receipt, *, payout=CUTOFF, gst=Decimal("1.80")):
    return Settlement(uuid4(), "Zomato", Dimension(uuid4(), "X", "Synthetic outlet", "outlet"), "R1", "S1",
                      DateRange(date(2026, 11, 29), date(2026, 11, 30)), payout, "ref123", "source status",
                      SettlementComponents(Decimal(100), Decimal(10), gst, ZERO, ZERO, ZERO), Decimal("88.20"), receipt,
                      SourceRef("Aggregator payouts", 2))


def link(amount, *, posting=CUTOFF, balanced=True, narration="credit REF123"):
    return BankLink(uuid4(), posting, posting, "BANK-1", narration, amount, amount, balanced, SourceRef("Bank statement", 2))


@pytest.mark.parametrize(("recorded", "credit", "expected"), [
    ("88.20", "88.20", PayoutStatus.RECONCILED), ("87.20", "87.20", PayoutStatus.SHORT),
    ("89.20", "89.20", PayoutStatus.EXCESS), ("88.20", None, PayoutStatus.MISSING_CREDIT),
    ("88.20", "89.20", PayoutStatus.UNRESOLVED), (None, None, PayoutStatus.MISSING_CREDIT),
])
def test_payout_status_requires_bank_evidence(recorded, credit, expected):
    row = make_settlement(Decimal(recorded) if recorded else None)
    links = (link(Decimal(credit)),) if credit else ()
    assert classify_settlement(row, links, CUTOFF)[0] == expected


def test_pending_timing_duplicate_reference_and_missing_tax():
    pending = make_settlement(None, payout=date(2026, 12, 2))
    assert classify_settlement(pending, (), CUTOFF)[0] == PayoutStatus.PENDING
    row = make_settlement(Decimal("88.20"))
    bank = link(Decimal("88.20"), posting=date(2026, 11, 29))
    assert classify_settlement(row, (bank,), CUTOFF)[0] == PayoutStatus.TIMING
    assert classify_settlement(row, (bank, bank), CUTOFF)[0] == PayoutStatus.UNRESOLVED
    assert classify_settlement(row, (link(Decimal("88.20"), narration="credit REF1234"),), CUTOFF)[0] == PayoutStatus.UNRESOLVED
    incomplete = make_settlement(Decimal("88.20"), gst=None)
    assert classify_settlement(incomplete, (bank,), CUTOFF)[0] == PayoutStatus.UNRESOLVED


@pytest.fixture(scope="module")
def workbook():
    if not WORKBOOK.exists() or not DATABASE.exists():
        pytest.skip("Local workbook and remediated DuckDB snapshot are required.")
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    yield book
    book.close()


def records(workbook, name):
    iterator = iter(workbook[name].values)
    headers = next(iterator)
    return [dict(zip(headers, row)) for row in iterator if row and row[0] is not None]


def test_october_zomato_reconciles_sales_settlements_and_bank_independently(workbook):
    period = month_period(2026, 10)
    settlements = records(workbook, "Aggregator payouts")
    october = [row for row in settlements if row["Aggregator"] == "Zomato" and row["Payout date"]
               and period.contains(row["Payout date"].date())]
    cutoff_receipts = [row for row in october if row["Amount received"] is not None]
    scheduled = sum(dec(row["Payout expected"]) for row in october)
    recorded = sum(dec(row["Amount received"]) for row in cutoff_receipts)
    bank = defaultdict(list)
    for row in records(workbook, "Bank statement"):
        if row["Deposit (Cr)"] and period.contains(row["Txn date"].date()) and row["Narration"]:
            for reference in set(re.findall(r"[a-z0-9]+", row["Narration"].casefold())):
                bank[reference].append(dec(row["Deposit (Cr)"]))
    assert all(bank[row["UTR"].casefold()] == [dec(row["Amount received"])] for row in cutoff_receipts)
    raw_sales = records(workbook, "Daily sales")
    pos = [row for row in raw_sales if row["Channel"] == "Zomato" and period.contains(row["Date"].date())]
    with open_finance(DATABASE) as data:
        engine = AggregatorReconciliation(data)
        cohort = engine.reconcile(PayoutQuery(period, ("Zomato",), basis="payout_date")).value
        assert (cohort.expected_payout, cohort.recorded_receipts, cohort.total_verified_credit) == (scheduled, recorded, recorded)
        assert cohort.missing_unpaid_expected + cohort.confirmed_shortfall == scheduled - recorded
        assert cohort.verified_settlements == len(cutoff_receipts)
        bank_date = engine.reconcile(PayoutQuery(period, ("Zomato",), basis="bank_posting_date")).value
        assert bank_date.verified_credit_in_period == recorded
        bridge = engine.sales_period_bridge(PayoutQuery(period, ("Zomato",))).value
        assert bridge.pos_sales == sum(dec(row["Net sales"]) for row in pos)
        assert bridge.pos_sales_in_period_verified == bridge.pos_sales
        assert bridge.attributable_components.commission_gst == sum(dec(row["GST on commission"]) for row in pos)
        assert bridge.cross_boundary_settlements and bridge.unallocated_deductions > ZERO
        assert bridge.expected_for_sales_period is None
        assert any(item.components and item.components.tds is None for item in bridge.slices)
        full = engine.reconcile().value
        assert full.rounded_tax_settlements == len(settlements)
        assert full.expected_payout == sum(dec(row["Payout expected"]) for row in settlements)
        assert full.recorded_receipts == sum(dec(row["Amount received"]) for row in settlements if row["Amount received"] is not None)
        assert full.pending_expected == sum(dec(row["Payout expected"]) for row in settlements if row["Status"] == "Pending - not yet due")
