from datetime import date
from decimal import Decimal as D

import pytest

from ledgerflow.finance.cash_flow import CashEvent, CashPlan, plan_scheduled_obligations, simulate_cash_flow
from ledgerflow.finance.common import DateRange
from test_finance_bank import finance


PERIOD = DateRange(date(2026, 12, 1), date(2026, 12, 7))


def test_scheduled_scenarios_use_only_pending_receipts_and_known_vendor_obligations(finance):
    regular = plan_scheduled_obligations(finance, PERIOD)
    accelerated = plan_scheduled_obligations(finance, PERIOD, pay_overdue_on_start=True)
    base = simulate_cash_flow(finance, PERIOD, regular).value
    accelerated_result = simulate_cash_flow(finance, PERIOD, accelerated).value
    assert len(regular.events) == 23 and len(accelerated.events) == 66
    assert base.opening_balance == D("19165031.95") and base.inflows == D("999246.99")
    assert base.outflows == D("623286.10") and base.closing_balance == D("19540992.84")
    assert accelerated_result.inflows == base.inflows
    assert accelerated_result.outflows == D("2852913.70") and accelerated_result.closing_balance == D("17311365.24")


def test_scenario_detects_first_negative_day_without_projecting_extra_movements(finance):
    plan = CashPlan((CashEvent("withdrawal", PERIOD.start, "outflow", D("20000000"), "Stress assumption"),
                     CashEvent("receipt", PERIOD.end, "inflow", D("1000000"), "Stress recovery")))
    report = simulate_cash_flow(finance, PERIOD, plan)
    assert report.value.first_negative_date == PERIOD.start
    assert report.value.minimum_daily_balance == D("-834968.05")
    assert report.value.closing_balance == D("165031.95") and len(report.value.days) == 7
    assert report.verification == "scenario_from_verified_opening"


def test_scenario_rejects_duplicate_outside_or_uncovered_inputs(finance):
    event = CashEvent("duplicate", PERIOD.start, "inflow", D(1), "Manual assumption")
    with pytest.raises(ValueError, match="Duplicate"):
        simulate_cash_flow(finance, PERIOD, CashPlan((event, event)))
    with pytest.raises(ValueError, match="within"):
        simulate_cash_flow(finance, PERIOD, CashPlan((CashEvent("early", date(2026, 11, 30), "inflow", D(1), "Early"),)))
    with pytest.raises(ValueError, match="verified closing"):
        simulate_cash_flow(finance, PERIOD, account="Outlet cash")
    with pytest.raises(ValueError, match="day after"):
        simulate_cash_flow(finance, DateRange(date(2026, 12, 2), PERIOD.end))
    with pytest.raises(ValueError, match="without rounding"):
        CashEvent("precision", PERIOD.start, "inflow", D("1.00001"), "Invalid precision")
