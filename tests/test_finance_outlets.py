from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from ledgerflow.finance.common import Dimension, month_period, open_finance
from ledgerflow.finance.outlets import _rank, outlet_channels, outlet_month_over_month, rank_outlets
from ledgerflow.finance.sales import Sale, SalesGroup, SalesQuery, sales_totals
from test_finance_sales import DATABASE, dec, source_sales


def test_ties_use_competition_ranks_and_exclude_central_kitchen():
    day = date(2026, 11, 1)
    groups = []
    for label, kind, amount in (("A", "outlet", 10), ("B", "outlet", 10), ("C", "outlet", 5), ("D", "central_kitchen", 99)):
        dimension = Dimension(uuid4(), label, label, kind)
        metrics = sales_totals([Sale(day, dimension.id, label, "channel", 1, Decimal(amount), Decimal(0), Decimal(0),
                                    Decimal(amount), Decimal(0), Decimal(amount), None)])
        groups.append(SalesGroup(None, dimension, None, metrics, 1, ()))
    assert {outlet.code: rank for outlet, rank in _rank(tuple(groups), "net_sales").items()} == {"A": 1, "B": 1, "C": 3}


def test_november_rankings_and_outlet_growth_are_excel_backed(source_sales):
    def totals(month):
        return {name: sum(dec(row["Net sales"]) for row in source_sales if row["Outlet"] == name and row["Date"].month == month)
                for name in {row["Outlet"] for row in source_sales}}
    october, november = totals(10), totals(11)
    order = sorted(november, key=lambda name: (-november[name], name))
    with open_finance(DATABASE) as data:
        result = rank_outlets(data, SalesQuery(month_period(2026, 11))).value
        assert [row.sales.outlet.label for row in result.rows] == order
        assert result.best[0].label == order[0]
        assert result.worst[0].label == order[-1]
        assert result.contribution_denominator == sum(november.values())
        changes = outlet_month_over_month(data, 2026, 11).value
        assert {row.outlet.label: row.net_change for row in changes} == {name: november[name] - october[name] for name in november}
        combined = outlet_channels(data, SalesQuery(month_period(2026, 11), (order[0], order[-1]), ("ZOMATO",)))
        assert len(combined.value) == 2 and all(item.channel == "zomato" for item in combined.value)
