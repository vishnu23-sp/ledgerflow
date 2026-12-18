from datetime import date
from decimal import Decimal as D

from ledgerflow.finance.common import DateRange, open_finance
from ledgerflow.finance.tender_variance import TenderAmounts, VarianceQuery, _classify, analyze_tender_variance
from test_finance_bank import finance


def test_variance_zero_net_preserves_shortage_and_overage():
    tenders = TenderAmounts(D(100), D(30), D(80), D(50))
    assert tenders.differences() == (D(-20), D(20), D(0))
    assert _classify(*tenders.differences()) == "offsetting tender variances"
    incomplete = TenderAmounts(D(100), D(30), None, D(50))
    assert incomplete.differences() == (None, D(20), None)
    assert _classify(*incomplete.differences()) == "incomplete"


def test_variance_totals_tie_and_petty_cash_is_separate(finance):
    result = analyze_tender_variance(finance).value
    assert (result.totals.cash_difference, result.totals.upi_difference, result.totals.net_difference) == (
        D("-93087"), D("80717"), D("-12370"),
    )
    assert result.totals.observations == 159 and result.totals.offsets == 84
    assert result.totals.cash_overage - result.totals.cash_shortage == result.totals.cash_difference
    assert all(row.pos_matches and row.reported_control_matches for row in result.observations)
    assert len({(row.day, row.outlet.id) for row in result.petty_cash_context}) == len(result.petty_cash_context) == 42
    assert sum(totals.observations for _, totals in result.by_outlet) == result.totals.observations


def test_variance_outlet_date_filter_and_empty_coverage(finance):
    period = DateRange(date(2026, 10, 1), date(2026, 10, 31))
    rows = analyze_tender_variance(finance, VarianceQuery(period, ("BLR01",))).value.observations
    assert rows and all(period.contains(row.day) and row.outlet.code == "BLR01" for row in rows)
    future = analyze_tender_variance(finance, VarianceQuery(DateRange(date(2026, 12, 1), date(2026, 12, 2))))
    assert future.value.totals.net_difference is None and future.verification == "no_records"
