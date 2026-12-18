from datetime import date
from decimal import Decimal, localcontext
from hashlib import sha256
import re
from uuid import uuid4

import duckdb
import pytest

from ledgerflow.db import initialize_schema, open_database
from ledgerflow.finance.ageing import analyze_ageing
from ledgerflow.finance.aggregators import AggregatorReconciliation, PayoutQuery, PayoutStatus, classify_settlement
from ledgerflow.finance.common import DateRange, Dimension, FinanceData, SourceRef, growth, money_sum, month_period, open_finance
from ledgerflow.finance.outlets import _rank, compare_outlets, rank_outlets
from ledgerflow.finance.payables import PaymentEvidence, analyze_payables, classify_invoice, payable_totals
from ledgerflow.finance.sales import Sale, SalesGroup, SalesQuery, compare_sales, sales_totals, verify_pos_grain
from test_finance_ageing import invoice
from test_finance_aggregators import link, make_settlement, records, workbook
from test_finance_sales import DATABASE, dec


CUTOFF = date(2026, 11, 30)
D = Decimal


@pytest.fixture
def sample_db():
    with duckdb.connect(":memory:") as conn:
        initialize_schema(conn)
        book = conn.execute("""
            INSERT INTO ledgerflow.raw_workbook (file_name, sha256, currency_code, reporting_date)
            VALUES ('synthetic.xlsx', ?, 'INR', ?) RETURNING workbook_id
        """, ["a" * 64, CUTOFF]).fetchone()[0]
        counts = {}

        def source(sheet):
            if sheet not in counts:
                conn.execute("INSERT INTO ledgerflow.raw_worksheet VALUES (?, ?, ?)", [book, sheet, len(counts) + 1])
                counts[sheet] = 1
            counts[sheet] += 1
            return conn.execute("""
                INSERT INTO ledgerflow.raw_source_row (workbook_id, sheet_name, excel_row, row_role, cells)
                VALUES (?, ?, ?, 'detail', '{}') RETURNING source_row_id
            """, [book, sheet, counts[sheet]]).fetchone()[0]

        outlet_source = source("Outlets")
        location = conn.execute("""
            INSERT INTO ledgerflow.dim_location (workbook_id, source_row_id, outlet_code, location_name, location_type)
            VALUES (?, ?, 'X', 'Test outlet', 'outlet') RETURNING location_id
        """, [book, outlet_source]).fetchone()[0]
        platform = conn.execute("""
            INSERT INTO ledgerflow.dim_platform_outlet (workbook_id, location_id, source_row_id, platform, restaurant_id)
            VALUES (?, ?, ?, 'Zomato', 'R1') RETURNING platform_outlet_id
        """, [book, location, outlet_source]).fetchone()[0]
        account = conn.execute("""
            INSERT INTO ledgerflow.dim_account (workbook_id, source_row_id, account_label, account_type)
            VALUES (?, ?, 'Test bank', 'current') RETURNING account_id
        """, [book, source("Bank statement")]).fetchone()[0]

        def sale(day, channel="Zomato"):
            conn.execute("""
                INSERT INTO ledgerflow.fact_daily_sale (workbook_id, source_row_id, location_id, sale_date, channel, orders,
                    gross_sales, net_sales, total_billed, aggregator_commission, commission_gst, penalties)
                VALUES (?, ?, ?, ?, ?, 1, 100, 100, 105, 10, 1.80, 0)
            """, [book, source("Daily sales"), location, day, channel])

        def settlement(ref, start, end, *, scheduled=CUTOFF, received=None, advertising=D(0), tds=D(0), restaurant="R1"):
            days = (end - start).days + 1
            reported_expected = D("88.20") * days - (advertising or D(0)) - (tds or D(0))
            return conn.execute("""
                INSERT INTO ledgerflow.fact_aggregator_payout (workbook_id, source_row_id, platform_outlet_id, source_platform,
                    source_restaurant_id, settlement_id, period_start, period_end, reported_payout_date, net_order_value,
                    commission, commission_gst, penalties, ads_promotions, tds, expected_payout, amount_received, utr)
                VALUES (?, ?, ?, 'Zomato', ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, 'PAYOUT1') RETURNING payout_id
            """, [book, source("Aggregator payouts"), platform, restaurant, ref, start, end, scheduled, 100 * days,
                  10 * days, D("1.80") * days, advertising, tds, reported_expected, received]).fetchone()[0]

        def credit(payout, posting, amount):
            bank = conn.execute("""
                INSERT INTO ledgerflow.fact_bank_transaction (workbook_id, source_row_id, account_id, transaction_date, narration, deposit)
                VALUES (?, ?, ?, ?, 'credit PAYOUT1', ?) RETURNING bank_transaction_id
            """, [book, source("Bank statement"), account, posting, amount]).fetchone()[0]
            conn.execute("""
                INSERT INTO ledgerflow.recon_bank_allocation (workbook_id, bank_transaction_id, payout_id, allocated_amount, match_method)
                VALUES (?, ?, ?, ?, 'synthetic matched')
            """, [book, bank, payout, amount])

        yield FinanceData(conn, book), sale, settlement, credit


def test_split_credit_reconciles_once_per_bank_posting_month(sample_db):
    data, sale, settlement, credit = sample_db
    day = date(2026, 10, 31)
    sale(day)
    payout = settlement("S1", day, day, scheduled=day, received=D("88.20"))
    credit(payout, day, D("60.00"))
    credit(payout, date(2026, 11, 1), D("28.20"))
    engine = AggregatorReconciliation(data)
    october, november = [engine.reconcile(PayoutQuery(month_period(2026, month), basis="bank_posting_date")).value
                         for month in (10, 11)]
    assert october.total_verified_credit == october.verified_credit_in_period == D("60.00")
    assert november.total_verified_credit == november.verified_credit_in_period == D("28.20")
    assert october.verified_credit_for_selected_settlements == november.verified_credit_for_selected_settlements == D("88.20")
    assert october.rows[0].status == PayoutStatus.TIMING
    assert SourceRef("Outlets", 2) in october.rows[0].evidence


def test_two_settlements_cannot_share_pos_days_even_outside_requested_period(sample_db):
    data, sale, settlement, _ = sample_db
    september = date(2026, 9, 30)
    october = date(2026, 10, 1)
    sale(september)
    sale(october)
    settlement("outside-only", september, september)
    settlement("overlap", september, october)
    bridge = AggregatorReconciliation(data).sales_period_bridge(PayoutQuery(DateRange(october, october))).value
    assert bridge.pos_sales == D(100)
    assert bridge.supported_sales_rows == 0
    assert bridge.slices[0].components is None
    assert bridge.expected_for_sales_period is None


def test_cross_month_deductions_do_not_become_zero_or_invented_allocations(sample_db):
    data, sale, settlement, _ = sample_db
    september = date(2026, 9, 30)
    october = date(2026, 10, 1)
    sale(september)
    sale(october)
    settlement("crossing", september, october, advertising=D(10), tds=None)
    bridge = AggregatorReconciliation(data).sales_period_bridge(PayoutQuery(DateRange(october, october))).value
    assert bridge.pos_sales_in_period_verified == D(100)
    assert bridge.attributable_components.advertising is None
    assert bridge.attributable_components.tds is None
    assert bridge.unallocated_advertising == D(10)
    assert bridge.unallocated_tds is None and bridge.unallocated_deductions is None
    assert bridge.expected_for_sales_period is None


def test_bridge_rejects_a_complete_payout_claim_outside_sales_coverage(sample_db):
    data, sale, settlement, _ = sample_db
    day = date(2026, 10, 1)
    sale(day)
    settlement("one-day", day, day)
    engine = AggregatorReconciliation(data)
    supported = engine.sales_period_bridge(PayoutQuery(DateRange(day, day)))
    partial = engine.sales_period_bridge(PayoutQuery(month_period(2026, 10)))
    assert supported.value.expected_for_sales_period == D("88.20")
    assert partial.value.whole_settlements_for_sales_period == D("88.20")
    assert partial.value.expected_for_sales_period is None
    assert any("outside" in item for item in partial.warnings)


def test_inconsistent_platform_mapping_keeps_settlement_visible_without_attribution(sample_db):
    data, sale, settlement, _ = sample_db
    sale(CUTOFF)
    settlement("wrong-restaurant", CUTOFF, CUTOFF, restaurant="R2")
    report = AggregatorReconciliation(data).reconcile()
    row, = report.value.rows
    assert row.settlement.outlet.id is None
    assert not row.daily_pos_matches and not row.settlement.mapping_evidence
    assert row.settlement.source == SourceRef("Aggregator payouts", 2)


def test_duplicate_normalized_sources_are_rejected(sample_db):
    data, sale, settlement, _ = sample_db
    sale(CUTOFF)
    sale(CUTOFF, "  ZOMATO  ")
    with pytest.raises(ValueError, match="Duplicate POS rows"):
        AggregatorReconciliation(data)
    with pytest.raises(ValueError, match="Duplicate POS rows"):
        compare_sales(data, SalesQuery(channels=("zomato",)), SalesQuery(channels=("ZOMATO",)))
    settlement("duplicate", CUTOFF, CUTOFF)
    settlement(" DUPLICATE ", CUTOFF, CUTOFF)
    with pytest.raises(ValueError, match="Duplicate normalized aggregator"):
        AggregatorReconciliation(data)
    verify_pos_grain([(None, CUTOFF, "Zomato"), (None, CUTOFF, "Zomato")])


def test_decimal_results_are_independent_of_caller_precision():
    with localcontext() as context:
        context.prec = 6
        assert money_sum((D("100000.1234"), D("0.1111"))) == D("100000.2345")
        assert classify_invoice(D("100000.1234"), D("99999.1233"))[1] == D("1.0001")
        assert growth(D("100000001.0001"), D("100000000")) == D("0.0000")
        assert make_settlement(D("88.20")).components.expected == D("88.20")


def test_average_order_value_ranks_by_exact_ratio():
    groups = []
    for name, net in (("Lower", D("10000")), ("Higher", D("10000.1"))):
        outlet = Dimension(uuid4(), name, name, "outlet")
        sales = [Sale(CUTOFF, outlet.id, name, "Zomato", 10000, net, D(0), D(0), net, D(0), net,
                      SourceRef("Daily sales", 2))]
        groups.append(SalesGroup(None, outlet, None, sales_totals(sales), 1, ()))
    assert groups[0].metrics.average_order_value == groups[1].metrics.average_order_value
    assert {outlet.label: rank for outlet, rank in _rank(tuple(groups), "average_order_value").items()} == {"Higher": 1, "Lower": 2}


def test_unknown_payment_date_and_balance_remain_distinct_from_timing_and_zero():
    settlement = make_settlement(D("88.20"), payout=None)
    assert classify_settlement(settlement, (link(D("88.20")),), CUTOFF)[0] == PayoutStatus.RECONCILED
    assert payable_totals([invoice(CUTOFF, None)]).positive_outstanding is None


def test_partial_comparison_exposes_amounts_without_making_a_change_claim(workbook):
    period = month_period(2026, 10)
    incomplete = DateRange(date(2026, 8, 31), date(2026, 9, 30))
    with open_finance(DATABASE) as data:
        report = compare_sales(data, SalesQuery(period, channels=(" ZOMATO ",)), SalesQuery(incomplete, channels=("zomato",)))
        assert report.current.value.net_sales > 0 and report.baseline.value.net_sales > 0
        assert report.net_change is None and report.net_growth_percent is None
        assert all(item.net_change is None for item in compare_outlets(data, period, incomplete).value)
        with pytest.raises(ValueError, match="calendar date"):
            analyze_ageing(data, age_on=0)


def test_original_workbook_reverification_and_open_vendor_trace(workbook):
    sales = records(workbook, "Daily sales")
    purchases = records(workbook, "Purchase invoices")
    payouts = records(workbook, "Aggregator payouts")
    bank = records(workbook, "Bank statement")
    all_credits = [row for row in bank if row["Deposit (Cr)"] is not None]
    november = {}
    for row in sales:
        if row["Date"].month == 11:
            november[row["Outlet"]] = november.get(row["Outlet"], D(0)) + dec(row["Net sales"])
    balances = {}
    for row in purchases:
        vendor = row["Vendor ID"]
        balances[vendor] = balances.get(vendor, D(0)) + dec(row["Invoice total"]) - dec(row["Amount paid"])
    october = [row for row in payouts if row["Aggregator"] == "Zomato" and row["Payout date"].month == 10]
    expected = sum(dec(row["Net order value"]) - sum(dec(row[key]) for key in
                   ("Commission", "GST on commission (18%)", "Penalties", "Ads / promotions", "TDS 194-O")) for row in october)
    raw_credits = [row for row in all_credits if row["Txn date"].month == 10]
    received = [row for row in october if row["Amount received"] is not None]
    distinct = set()
    bank_total = D(0)
    for payout in received:
        matches = [(i, row) for i, row in enumerate(raw_credits) if payout["UTR"].casefold()
                   in re.findall(r"[a-z0-9]+", (row["Narration"] or "").casefold())]
        (index, movement), = matches
        assert index not in distinct
        distinct.add(index)
        bank_total += dec(movement["Deposit (Cr)"])
        if dec(payout["Amount received"]) < dec(payout["Payout expected"]):
            assert sum(dec(row["Deposit (Cr)"]) for row in all_credits if payout["UTR"].casefold()
                       in re.findall(r"[a-z0-9]+", (row["Narration"] or "").casefold())) == dec(movement["Deposit (Cr)"])
    for unpaid in (row for row in october if row["Amount received"] is None):
        assert not any(dec(credit["Deposit (Cr)"]) == dec(unpaid["Payout expected"]) for credit in all_credits)
    with open_finance(DATABASE) as data:
        rank = rank_outlets(data, SalesQuery(month_period(2026, 11))).value
        assert rank.best[0].label == max(november, key=november.get)
        assert rank.rows[0].sales.metrics.net_sales == max(november.values())
        result = analyze_payables(data).value
        assert result.totals.outstanding == sum(balances.values())
        assert result.totals.vendors_with_outstanding == sum(amount > 0 for amount in balances.values())
        exception_rows = [row for row in result.invoices if row.payment_evidence in
                          (PaymentEvidence.MISSING_REFERENCE, PaymentEvidence.DISCREPANCY)]
        assert len(exception_rows) == 3
        assert all(row.review_evidence and not row.bank_links and row.verified_paid is None for row in exception_rows)
        cohort = AggregatorReconciliation(data).reconcile(PayoutQuery(month_period(2026, 10), ("Zomato",), basis="payout_date")).value
        assert cohort.expected_payout == expected and cohort.verified_credit_in_period == bank_total
        assert cohort.missing_unpaid_expected == sum(dec(row["Payout expected"]) for row in october if row["Amount received"] is None)
        assert cohort.confirmed_shortfall == expected - bank_total - cohort.missing_unpaid_expected


def test_explicit_workbook_scope_and_read_only_storage(tmp_path):
    path = tmp_path / "ledgerflow.duckdb"
    with open_database(path) as conn:
        initialize_schema(conn)
        workbook = conn.execute("""
            INSERT INTO ledgerflow.raw_workbook (file_name, sha256, currency_code, reporting_date)
            VALUES ('first', ?, 'INR', ?), ('second', ?, 'INR', ?) RETURNING workbook_id
        """, ["1" * 64, CUTOFF, "2" * 64, CUTOFF]).fetchall()[0][0]
    original = sha256(path.read_bytes()).digest()
    with pytest.raises(ValueError, match="Select one imported workbook"):
        with open_finance(path):
            pass
    with open_finance(path, workbook) as data:
        assert data.query("SELECT file_name FROM ledgerflow.raw_workbook WHERE workbook_id = ?") == [("first",)]
        with pytest.raises(duckdb.Error, match="read-only"):
            data.query("UPDATE ledgerflow.raw_workbook SET file_name = 'changed' WHERE workbook_id = ?")
    assert sha256(path.read_bytes()).digest() == original
