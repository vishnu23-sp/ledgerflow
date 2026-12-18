from datetime import date
from decimal import Decimal as D
from uuid import uuid4

import pytest

from ledgerflow.finance.bank import BankMovement, BankQuery, _account_balance, analyze_bank
from ledgerflow.finance.common import DateRange, SourceRef, money_sum, open_finance
from test_finance_sales import DATABASE


@pytest.fixture
def finance():
    if not DATABASE.is_file():
        pytest.skip("Remediated DuckDB snapshot is required.")
    with open_finance(DATABASE) as data:
        yield data


def test_bank_full_statement_ties_and_preserves_unclassified_money(finance):
    result = analyze_bank(finance)
    balance = next(account for account in result.value.accounts if account.verified)
    assert balance.opening == D("4500000") and balance.closing == balance.statement_closing == D("19165031.95")
    assert result.value.flow.count == 2086
    assert result.value.flow.credits == D("39086438.75") and result.value.flow.debits == D("24421406.80")
    assert money_sum(flow.net for _, flow in result.value.by_category) == result.value.flow.net
    assert dict(result.value.by_category)["Unclassified debit"].debits == D("188320")
    assert all(item.coverage is None for item in result.value.accounts if item.account != balance.account)


def test_filters_leave_balance_intact_and_count_each_receipt_once(finance):
    period = DateRange(date(2026, 10, 1), date(2026, 10, 31))
    full = analyze_bank(finance, BankQuery(period, "Main operating account"))
    payouts = analyze_bank(finance, BankQuery(period, "Main operating account", "credit", "Aggregator payout"))
    assert payouts.value.accounts == full.value.accounts
    assert 0 < payouts.value.flow.credits < full.value.flow.credits
    assert payouts.value.flow.debits == D(0)
    assert len({item.id for item in payouts.value.movements}) == payouts.value.flow.count
    assert all(period.contains(item.posting_date) for item in payouts.value.movements)


def test_missing_statement_and_future_dates_have_no_verified_closing_balance(finance):
    channel = analyze_bank(finance, BankQuery(account="Outlet cash"))
    assert channel.value.flow.credits is None and not channel.value.accounts[0].verified
    beyond = analyze_bank(finance, BankQuery(DateRange(date(2026, 12, 1), date(2026, 12, 2)), "Main operating account"))
    assert beyond.value.flow.count == 0 and beyond.value.accounts[0].closing is None
    with pytest.raises(ValueError, match="Select one bank account"):
        analyze_bank(finance, BankQuery(account="missing"))


def test_roll_forward_flags_control_mismatch_and_respects_statement_order():
    day = date(2026, 11, 30)
    account = uuid4()
    controls = [(day, D(100), SourceRef("Bank statement", 2))]
    rows = [BankMovement(uuid4(), account, day, day, "same ref", None, deposit, withdrawal, reported,
                         SourceRef("Bank statement", row), "Unclassified", "unresolved purpose")
            for row, deposit, withdrawal, reported in ((3, D(8), None, D(109)), (4, None, D(3), D(105)))]
    balance = _account_balance("Test", rows, controls, DateRange(day, day))
    assert balance.closing == balance.statement_closing == D(105)
    assert not balance.verified and balance.balance_differences == (SourceRef("Bank statement", 3),)
    assert not _account_balance("Test", rows, controls + [(day, D(99), controls[0][2])], DateRange(day, day)).verified
