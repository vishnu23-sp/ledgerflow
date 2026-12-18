"""Project verified financial answers into report sections without recalculating them."""

from collections.abc import Iterable
from calendar import monthrange
from datetime import date
from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from ledgerflow.agents.answer import Answer
from ledgerflow.agents.contracts import Fact, ReportingContext, ToolResult
from ledgerflow.agents.intent import ValidatedCall
from ledgerflow.presentation import indian_value
from ledgerflow.finance.common import money_difference, money_sum
from ledgerflow.reports.intent import ReportMode, report_mode
from ledgerflow.reports.models import Chart, ChartSeries, Dates, FinancialReport, Finding, ReportSection


_LEADS = {
    "sales": ("Net sales", "Current net sales", "Baseline net sales", "Net sales change"),
    "aggregator": ("Bank-verified credits", "Expected payout", "POS net sales"),
    "payables": ("Outstanding vendor balances", "Vendors with outstanding balances"),
    "ageing": ("Amount meeting age threshold", "Upcoming amount", "Overdue outstanding", "Overdue invoices"),
    "bank": ("Posted credits", "Posted debits", "Net posted movement", "Posted movements"),
    "tender_variance": ("Net variance", "Cash difference", "UPI difference"),
    "cash_flow": ("Simulated closing balance", "Verified opening balance", "Simulated inflows", "Simulated outflows"),
    "verify": ("Checks matched", "Checks run", "Integrity failures"),
    "source": ("Rows found", "Rows missing"),
}

_EXPLANATIONS = {
    "sales": "Net sales reflect discounts and exclude GST.",
    "outlets": "Outlet rankings use the selected sales metric. Profit requires reliable expense allocations.",
    "bank": "Movement figures use the selected dates and filters. Reported account balances describe the whole account.",
}

_CASH_SCOPES = {
    "pay_overdue_only": "Immediate payment-only scenario. Only overdue supplier bills are paid on day one.",
    "pay_payables": "Payment-only scenario. Selected positive invoice balances are paid on day one.",
    "scheduled_and_overdue": "Scheduled projection. Includes in-period receipts and bills, plus overdue bills paid on day one.",
    "scheduled": "Scheduled projection. Includes in-period receipts and bills at their recorded dates.",
    "manual": "Scenario based on the dated movements supplied in the request.",
}


def period_name(start: date, end: date) -> str:
    if start.year == end.year and start.month == end.month and start.day == 1 and end.day == monthrange(end.year, end.month)[1]:
        return start.strftime("%B %Y")
    if start == end:
        return start.strftime("%d %b %Y")
    return f"{start:%d %b %Y} to {end:%d %b %Y}"


def _kpis(result: ToolResult, call: ValidatedCall, comparison: Dates | None) -> tuple[Fact, ...]:
    facts = {fact.label: fact for fact in result.facts}
    if call.tool == "bank":
        accounts = [row for row in result.rows if any(fact.label == "Opening balance" for fact in row.facts)]
        if len(accounts) == 1:
            facts.update((fact.label, fact) for fact in accounts[0].facts)
        keys = ("Opening balance", "Closing balance", "Posted credits", "Posted debits", "Net posted movement", "Posted movements")
    elif call.tool == "aggregator":
        keys = ("Expected payout", "Bank-verified credits", "Expected minus matched credits for payout-date settlements",
                "Reconciliation gap", "Expected amount with missing bank credit", "Confirmed shortfall", "POS net sales")
    elif call.tool == "cash_flow":
        keys = ("Simulated closing balance", "Verified opening balance", "Simulated inflows", "Simulated outflows",
                "Net cash movement", "Minimum simulated daily balance")
    elif call.tool == "payables":
        keys = ("Outstanding vendor balances", "Vendors with outstanding balances", "Open invoices",
                "Recorded cumulative payments", "Bank-verified allocated payments")
    elif call.tool == "sales" and comparison:
        keys = tuple(name for name in facts if name.startswith(("Current ", "Baseline "))) + ("Net sales change", "Growth")
    elif call.tool == "outlets":
        first = next((row for row in result.rows if row.facts), None)
        return tuple(fact.model_copy(update={"label": f"{first.label} · {fact.label}"}) for fact in first.facts[:2]) if first else ()
    else:
        keys = _LEADS.get(call.tool, ())
    return tuple(facts[key] for key in keys if key in facts) or result.facts[:4]


def metric_label(label: str, section: ReportSection) -> str:
    if label == "Expected minus matched credits for payout-date settlements":
        return "Reconciliation gap"
    if label == "Expected amount with missing bank credit":
        return "Missing bank evidence"
    if label == "Simulated closing balance":
        return "Projected closing balance"
    if section.comparison and label.startswith(("Current ", "Baseline ")):
        prefix, _, metric = label.partition(" ")
        dates = section.comparison if prefix == "Baseline" else _period(section.result)
        return f"{period_name(dates.start, dates.end)} · {metric}" if dates else label
    return label


def _period(result: ToolResult) -> Dates | None:
    if result.start is None and result.end is None:
        return None
    return Dates(start=result.start, end=result.end)


def _display(fact: Fact, result: ToolResult) -> str:
    return f"{fact.label} - {indian_value(fact.value, fact.unit, result.currency)}"


def _summary(result: ToolResult, call: ValidatedCall) -> tuple[str, ...]:
    if result.status == "empty":
        return ("No matching financial records for this selection.",)
    facts = {fact.label: fact for fact in result.facts}
    preferred = tuple(facts[key] for key in _LEADS.get(call.tool, ()) if key in facts)
    lines = [_display(fact, result) for fact in (preferred or result.facts[:3])]
    if call.tool == "outlets" or not lines:
        if first := next((row for row in result.rows if row.facts), None):
            lines.append(f"{first.label} - " + ", ".join(_display(fact, result) for fact in first.facts[:2]))
        elif result.rows:
            lines.append(f"See the source breakdown for {result.title.lower()}.")
    if call.tool == "bank":
        closing = next((fact for row in result.rows for fact in row.facts if fact.label == "Closing balance"), None)
        if closing:
            lines.append(_display(closing, result))
    if call.tool == "cash_flow":
        lines.append(_CASH_SCOPES[call.arguments.scenario])
    if call.tool == "aggregator":
        for key in ("Expected amount with missing bank credit", "Confirmed shortfall", "Confirmed excess"):
            if key in facts and facts[key].value:
                lines.append(_display(facts[key], result))
        basis = next((labels[0] for name, labels in result.filters if name == "date_basis" and labels), "")
        if getattr(call.arguments, "view", None) == "sales_date_bridge":
            lines.append("This section follows point-of-sale dates. Cross-month deductions are included only where supported.")
        elif basis:
            lines.append(f"Settlements are selected by {basis.replace('_', ' ')}. POS sales use transaction dates and can settle later. "
                         "The reconciliation gap compares expected settlement payouts with matched bank credits.")
    if call.tool == "payables":
        lines.append("Recorded payments come from the invoice ledger. Bank-verified allocations describe payments linked to bank evidence.")
    if call.tool == "sales" and (change := facts.get("Net sales change")) and change.value is not None:
        if change.value == 0:
            lines.append("Net sales were unchanged across the selected periods.")
        else:
            direction = "increased" if change.value > 0 else "decreased"
            lines.append(f"Net sales {direction} by {indian_value(abs(change.value), 'money', result.currency)}.")
    if call.tool in _EXPLANATIONS and (call.tool != "sales" or any(
        "net sales" in fact.label.casefold() for fact in (*result.facts, *(item for row in result.rows for item in row.facts))
    )):
        lines.append(_EXPLANATIONS[call.tool])
    return tuple(lines or [result.title])


def _findings(result: ToolResult) -> tuple[Finding, ...]:
    rules = (
        ("Confirmed shortfall", "confirmed discrepancy", "Review the short settlement against the platform statement."),
        ("Confirmed excess", "confirmed discrepancy", "Confirm the excess receipt with the platform."),
        ("Expected amount with missing bank credit", "missing evidence", "Look for the bank credit and settlement reference."),
        ("Pending expected payout", "pending payment", "Recheck the payout after the scheduled payment date."),
        ("Advertising without supported daily allocation", "missing evidence", "Request a dated advertising deduction breakdown."),
        ("TDS without supported daily allocation", "missing evidence", "Request a dated TDS breakdown."),
        ("Missing payment reference invoices", "missing evidence", "Obtain payment references and match them to the bank."),
        ("Payment discrepancy invoices", "review", "Review the payment evidence against the recorded invoice balance."),
    )
    findings = [Finding(category=category, text=_display(fact, result), action=action)
                for key, category, action in rules for fact in result.facts if fact.label == key and fact.value]
    findings.extend(Finding(category="review", text=warning) for warning in dict.fromkeys(result.warnings))
    if row := next((item for item in result.rows if item.document_role == "highlight"), None):
        fact = next((item for item in row.facts if item.value is not None), None)
        if fact:
            ref = ", ".join(f"{item.worksheet}!{item.row}" for item in row.evidence)
            findings.insert(0, Finding(category="review", text=f"Largest unclassified movement · {row.label} · {_display(fact, result)} · {ref}",
                                       action="Review the statement and underlying payment evidence before assigning a category."))
    return tuple(findings)


def _chart(result: ToolResult, title: str, kind: str, groups: Iterable[tuple[str, tuple[Fact, ...]]],
           *, cap: int, same_category: bool = False) -> Chart | None:
    groups = tuple(groups)
    if not groups:
        return None
    width = len(groups[0][1])
    unit = groups[0][1][0].unit if width else None
    complete = [(label, facts) for label, facts in groups if len(facts) == width and width
                and all(fact.value is not None and fact.unit == unit for fact in facts)]
    if len(complete) * width < 2:
        return None
    selected = complete[:cap]
    notes = []
    if len(complete) > cap:
        notes.append(f"Chart shows the first {cap} rows in report order. The table includes the full selection.")
    if len(complete) != len(groups):
        notes.append("Unavailable values appear in the table and are omitted from this chart.")
    names = tuple(fact.label for fact in selected[0][1])
    series = tuple(ChartSeries(label=names[index] if not same_category else "Amount",
                               values=tuple(Decimal(facts[index].value) for _, facts in selected))
                   for index in range(width))
    return Chart(title=title, kind=kind, labels=tuple(label for label, _ in selected), series=series,
                 unit=unit, currency=result.currency, note=" ".join(notes))


def _charts(result: ToolResult, call: ValidatedCall, comparison: Dates | None, mode: ReportMode) -> tuple[Chart, ...]:
    facts = {fact.label: fact for fact in result.facts}
    chart = None
    detail = []
    if call.tool == "sales" and mode == "detailed":
        for role, kind in (("Daily sales", "line"), ("Sales by channel", "bars")):
            rows = (row for row in result.rows if row.document_role == role or row.document_role == f"Current period · {role}")
            focused = _chart(result, role, kind, ((row.label, row.facts[:1]) for row in rows),
                             cap=366 if kind == "line" else 16)
            if focused:
                detail.append(focused)
    if call.tool == "sales" and comparison and result.start and result.end:
        current, baseline = [facts.get(f"{prefix} {call.arguments.metric.replace('_', ' ')}")
                             for prefix in ("Current", "Baseline")]
        if current and baseline:
            chart = _chart(result, "Sales by reporting period", "bars", (
                (period_name(comparison.start, comparison.end), (baseline,)),
                (period_name(result.start, result.end), (current,)),
            ), cap=2, same_category=True)
    elif call.tool == "aggregator":
        if call.arguments.view == "by_outlet" and result.rows:
            groups = ((row.label, tuple(fact for name in ("Expected payout", "Bank-verified credits")
                                        for fact in row.facts if fact.label == name)) for row in result.rows)
        elif all(key in facts for key in ("Expected payout", "Bank-verified credits")):
            label = call.arguments.platforms[0].capitalize() if len(call.arguments.platforms) == 1 else "Selected settlements"
            groups = ((label, (facts["Expected payout"], facts["Bank-verified credits"])),)
            chart = _chart(result, "Expected and bank-verified payouts", "bars", groups, cap=1)
        else:
            groups = ()
        chart = chart or _chart(result, "Expected and bank-verified payouts by outlet", "bars", groups, cap=8)
        keys = ("Settlement net sales", "Commission", "GST on commission", "Penalties", "Advertising", "TDS withheld", "Expected payout")
        if mode != "executive" and all(key in facts and facts[key].value is not None for key in keys):
            totals = tuple(Decimal(facts[key].value) for key in keys)
            if money_difference(totals[0], money_sum(totals[1:-1])) == totals[-1]:
                bridge = Chart(title="Verified settlement deductions", kind="waterfall", labels=keys, unit="money",
                               currency=result.currency, series=(ChartSeries(label="Settlement deductions",
                               values=(totals[0], *(value.copy_negate() for value in totals[1:-1]), totals[-1])),))
                return (*((chart,) if chart else ()), bridge)
    elif call.tool == "bank":
        months = [(row.label, row.facts) for row in result.rows if row.document_role == "month"]
        chart = _chart(result, "Monthly credits and debits", "bars", months, cap=12)
        if chart is None:
            chart = _chart(result, "Posted credits and debits", "bars", ((name, (facts[name],)) for name in
                           ("Posted credits", "Posted debits") if name in facts), cap=2, same_category=True)
    elif call.tool == "tender_variance":
        chart = _chart(result, "Cash and UPI differences", "bars",
                       ((label, (facts[label],)) for label in ("Cash difference", "UPI difference") if label in facts),
                       cap=2, same_category=True)
    elif call.tool in {"sales", "outlets", "payables", "ageing", "cash_flow"} and result.rows:
        title, kind, keys, cap = {
            "sales": ("Sales breakdown", "line" if getattr(call.arguments, "group", "") in {"day", "week"} else "bars", (),
                      366 if getattr(call.arguments, "group", "") in {"day", "week"} else 16),
            "outlets": ("Outlet performance", "horizontal", ("Current net sales", "Baseline net sales") if comparison else (), 12),
            "payables": ("Highest outstanding vendor balances", "horizontal", ("Outstanding",), 6),
            "ageing": ("Outstanding balances by age", "bars", ("Outstanding",), 8),
            "cash_flow": ("Projected daily closing balance", "line", ("Daily closing balance",), 366),
        }[call.tool]
        if call.tool == "ageing" and call.arguments.view not in {"summary", "buckets"}:
            return ()
        groups = ((row.label, tuple(fact for key in keys for fact in row.facts if fact.label == key)
                   if keys else row.facts[:1]) for row in result.rows if row.document_role != "transaction" and row.facts
                   and (call.tool != "sales" or not row.document_role)
                   and (call.tool != "ageing" or row.document_role != "vendor"))
        chart = _chart(result, title, kind, groups, cap=cap)
        if chart and call.tool == "cash_flow":
            chart = chart.model_copy(update={"note": "The vertical scale is focused on the projected balance range to show daily movements."})
    return (*((chart,) if chart else ()), *detail)


def construct_report(answer: Answer, calls: tuple[ValidatedCall, ...], question: str, *,
                     identifier: UUID | None = None, generated_at: datetime | None = None,
                     mode: ReportMode | None = None, source_request_id: str | None = None,
                     delivery_request_id: str | None = None) -> FinancialReport:
    if answer.status != "answered" or not answer.sections or len(calls) != len(answer.sections):
        raise ValueError("A verified financial answer and its selected tools are required.")
    cutoff = answer.sections[0].cutoff
    if cutoff is None:
        raise ValueError("The report is missing its workbook cutoff.")
    scope = ReportingContext(start=None, cutoff=cutoff)
    mode = mode or report_mode(question)
    sections, periods = [], []
    for result, call in zip(answer.sections, calls, strict=True):
        comparison = None
        if baseline := getattr(call.arguments, "baseline", None):
            requested, _ = baseline.resolve(scope)
            comparison = Dates(start=requested.start, end=requested.end)
            periods.append(comparison)
        if period := _period(result):
            periods.append(period)
        method = result.methodology
        if call.tool == "sales" and comparison:
            method = ("Compare the selected POS measure over the two periods using the same filters. Net sales are after discounts "
                      "and loyalty redemptions and before GST. Percentage change uses the earlier period as the base."
                      if any(fact.label == "Net sales change" for fact in result.facts) else
                      "Compare the selected POS measure across both periods using the same filters.")
        elif call.tool == "sales" and any(fact.label == "Net sales" for fact in result.facts):
            method = "Sum POS net sales for the selected scope, after discounts and loyalty redemptions and before GST."
        assumptions = tuple(dict.fromkeys(
            note for note in result.assumptions if " at offset " not in note
            and (not note.startswith("Calendar weeks begin") or getattr(call.arguments, "group", None) == "week")
        ))
        sections.append(ReportSection(capability=call.tool, objective=getattr(call, "objective", None),
                                      result=result, comparison=comparison,
                                      summary=_summary(result, call), findings=_findings(result),
                                      charts=_charts(result, call, comparison, mode), kpis=_kpis(result, call, comparison),
                                      methodology=method, assumptions=assumptions, preserve_rows=(call.tool == "payables" and
                                      (getattr(call.arguments, "view", None) != "summary" or "all" in question.casefold().split()))))
    title = "Combined financial report"
    if len(sections) == 1:
        result, call = sections[0].result, calls[0]
        title = {"aggregator": "Payout reconciliation", "bank": "Bank activity and balances", "payables": "Vendor balances and payments",
                 "cash_flow": {"pay_overdue_only": "Immediate overdue-payment scenario", "pay_payables": "Immediate supplier-payment scenario",
                               "scheduled_and_overdue": "Scheduled cash flow including overdue bills"}.get(getattr(call.arguments, "scenario", ""),
                               "Scheduled cash-flow projection"), "source": "Workbook source evidence"}.get(call.tool, result.title)
        entities = next((values for field, values in result.filters if field in {"platforms", "outlets", "vendors"} and len(values) == 1), ())
        if entities:
            title = f"{entities[0].capitalize() if call.tool == 'aggregator' else entities[0]} {title.lower()}"
        if result.start and result.end:
            title += f" · {period_name(result.start, result.end)}"
        if sections[0].comparison:
            dates = sections[0].comparison
            title += f" vs {period_name(dates.start, dates.end)}"
    return FinancialReport(identifier=identifier or uuid4(), title=title if len(title) <= 180 else sections[0].result.title,
                           question=question, generated_at=generated_at or datetime.now(UTC), mode=mode,
                           source_request_id=source_request_id, delivery_request_id=delivery_request_id,
                           cutoff=cutoff, sections=tuple(sections),
                           period=Dates(start=min(item.start for item in periods), end=max(item.end for item in periods))
                           if periods else None)
