"""Plain-text Telegram rendering of verified agent answers."""

from calendar import month_abbr, month_name, monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
from unicodedata import category

from ledgerflow.agents.answer import Answer, render_answer
from ledgerflow.agents.contracts import Citation, Fact, ReportingContext, ResultRow, ToolResult
from ledgerflow.agents.intent import ValidatedCall
from ledgerflow.presentation import indian_value


def split_message(text: str, *, limit: int = 3900) -> tuple[str, ...]:
    if limit < 2:
        raise ValueError("A message limit must hold a Unicode code point.")
    chunks = []
    while text:
        units = 0
        cut = len(text)
        for i, character in enumerate(text):
            units += 1 if ord(character) <= 0xFFFF else 2
            if units > limit:
                cut = i
                break
        if cut < len(text):
            for separator in ("\n\n", "\n", " "):
                boundary = text.rfind(separator, 0, cut + 1)
                if boundary >= cut // 2 and boundary > 0:
                    cut = boundary
                    break
        fragment, text = text[:cut].strip(), text[cut:].lstrip()
        if fragment:
            chunks.append(fragment)
    return tuple(chunks)


@dataclass(frozen=True)
class TelegramReply:
    messages: tuple[str, ...]
    detail_pages: tuple[tuple[str, ...], ...] = ()


def _safe(text: str) -> str:
    return "".join(ch if category(ch) not in {"Cc", "Cf"} or ch == "\n" else " " for ch in text)


def _day(value: date) -> str:
    return f"{value.day} {month_abbr[value.month]} {value.year}"


def _date_range(start: date, end: date) -> str:
    if start == end:
        return _day(start)
    if (start.year, start.month, start.day) == (end.year, end.month, 1) and end.day == monthrange(end.year, end.month)[1]:
        return f"{month_name[start.month]} {start.year}"
    return f"{_day(start)} to {_day(end)}"


def _period(section: ToolResult, call: ValidatedCall | None) -> str:
    baseline = getattr(call.arguments, "baseline", None) if call else None
    if section.start and section.end:
        current = _date_range(section.start, section.end)
        if baseline and section.cutoff:
            prior, _ = baseline.resolve(ReportingContext(start=None, cutoff=section.cutoff))
            return f"Period · {current} compared with {_date_range(prior.start, prior.end)}"
        if call and call.tool in {"payables", "ageing"} and section.cutoff:
            as_of = getattr(call.arguments, "as_of", None) or section.cutoff
            return f"Invoice dates · {current}. Balances as of {_day(as_of)}."
        if call and call.tool == "aggregator":
            basis = dict(section.filters).get("date_basis", ())
            label = {
                ("payout_date",): "Payout dates", ("bank_posting_date",): "Bank posting dates",
                ("settlement_period",): "Settlement period",
            }.get(basis, "Period")
            if getattr(call.arguments, "view", "") == "sales_date_bridge":
                label = "Sales period"
            return f"{label} · {current}"
        return f"Period · {current}"
    cutoff = getattr(call.arguments, "as_of", None) if call else None
    return f"As of {_day(cutoff or section.cutoff)}" if cutoff or section.cutoff else ""


def _refs(items: tuple[Citation, ...], limit: int | None = None) -> str:
    refs = tuple(dict.fromkeys((item.worksheet, item.row) for item in items))
    return ", ".join(f"{sheet}!{row}" for sheet, row in refs[:limit])


def _display(fact: Fact, section: ToolResult) -> str:
    return indian_value(fact.value, fact.unit, section.currency)


def _rows(section: ToolResult, rows: tuple[ResultRow, ...], *, labels: tuple[str, ...] = (),
          limit: int = 3) -> list[str]:
    out = []
    for row in rows[:limit]:
        selected = [fact for fact in row.facts if not labels or fact.label in labels]
        if len(selected) == 1:
            out.append(f"• {row.label} — {_display(selected[0], section)}")
        elif selected:
            amounts = ", ".join(f"{fact.label.lower()} {_display(fact, section)}" for fact in selected)
            out.append(f"• {row.label} — {amounts}")
    return out


_CAVEATS = {
    "Part of the requested period falls outside the available POS reporting dates.":
        "The till records cover only part of the requested period.",
    "Part of the requested sales period falls outside the POS reporting dates.":
        "The till records cover only part of the requested period.",
    "Some sales rows have no verified outlet mapping.": "Some sales could not be assigned to an outlet.",
    "Non-restaurant locations and unmapped sales are shown without a restaurant rank or contribution percentage.":
        "Rankings include only identified restaurant outlets.",
    "The contribution denominator uses mapped restaurant sales. Unmapped sales are visible in the unfiltered outlet report.":
        "Rankings include only identified restaurant outlets.",
    "Bank-verified receipts cover a subset of settlements. Inspect pending and missing-credit categories separately.":
        "Bank statements confirm only some settlements.",
    "Some settlements need review for a payout or evidence difference.": "Some payouts still need reconciliation.",
    "Advertising or TDS for settlements crossing the boundary has no supported daily allocation.":
        "Some advertising charges and tax withheld cannot be split across sales dates.",
    "Some recorded payments lack full bank verification. Inspect the individual payment evidence.":
        "Bank statements have yet to confirm some recorded supplier payments.",
    "Some outstanding balances are unavailable because recorded paid amounts are missing.":
        "Missing payment records leave some supplier balances unknown.",
    "Some computed balances differ from their reported invoice balance controls.":
        "Some calculated balances differ from the balances recorded on invoices.",
    "Some invoices have unmapped vendors or locations and remain in the totals.":
        "The totals include bills that could not be assigned to a supplier or outlet.",
    "Some selected account or collection-route labels lack a covered bank statement.":
        "The workbook lacks statements for some accounts or collection routes.",
    "Some movements have an unverified purpose and remain in the totals.":
        "The totals include bank movements whose purpose is unconfirmed.",
    "The requested dates have incomplete statement coverage.": "Bank statements cover only part of this period.",
    "One or more opening or running balances could not be verified for the period.":
        "Some account balances could not be confirmed from statements.",
    "Unclassified balances or credits appear separately. Unknown balances cannot be summed.":
        "Some balances could not be assigned to an overdue category.",
    "Some observations have incomplete tender data or an unmapped outlet.":
        "Some cash or UPI records are incomplete or could not be assigned to an outlet.",
    "Some calculated variances differ from the recorded controls.":
        "Some cash or UPI differences do not match the amounts recorded in the workbook.",
    "Missing and short platform receipts are outside the scheduled inflows. Open vendor payment evidence remains in payables.":
        "The forecast excludes missing or short platform payouts. Some supplier payments still need bank confirmation.",
    "Some optional sales components are missing. Their aggregate is unavailable.":
        "Some sales components are unavailable in the source.",
}


def _payout(section: ToolResult, facts: dict[str, Fact], question: str, view: str, status: str | None,
            preview_rows: int) -> list[str]:
    def amount(label: str) -> str | None:
        fact = facts.get(label)
        return _display(fact, section) if fact is not None and fact.value is not None else None

    names = dict(section.filters).get("platforms", ())
    who = " and ".join(name.capitalize() for name in names) or "Delivery platforms"
    credited = amount("Bank-verified credits")
    expected = amount("Expected payout")
    sales = amount("POS net sales")
    deductions = [f"{label} — {value}" for label, pattern in (
        ("Commission", r"(?<!on )\bcommissions?\b"),
        ("GST on commission", r"\b(?:gst|tax)\b.*\bcommission\b"),
        ("Penalties", r"\b(?:penalty|penalties|fines)\b"),
        ("Advertising", r"\b(?:ads|advertising|promotions?)\b"),
        ("TDS withheld", r"\b(?:tds|tax withheld)\b"),
    ) if re.search(pattern, question, re.I) and (value := amount(label))]
    selected_status = {
        "missing_bank_credit": ("Expected amount with missing bank credit", "awaits bank confirmation"),
        "short_payment": ("Confirmed shortfall", "in confirmed short payments"),
        "excess_payment": ("Confirmed excess", "in confirmed excess payments"),
        "pending_payout": ("Pending expected payout", "in pending payouts"),
    }.get(status)
    if selected_status and (value := amount(selected_status[0])):
        lines = [f"{who} · {value} {selected_status[1]}."]
    elif view == "sales_date_bridge" and sales:
        lines = [f"{who} reported {sales} in net sales on the restaurant's sales dates."]
    elif deductions and view != "sales_and_paid":
        lines = [f"{who} deductions", *deductions]
    elif credited:
        context = f" against {expected} expected" if expected else ""
        lines = [f"The bank confirmed {credited} from {who}{context}."]
    elif expected:
        lines = [f"{who} had {expected} in expected payouts. Bank confirmation is unavailable for this selection."]
    else:
        lines = [section.title, "Verified payout amounts are unavailable for this selection."]
    if view == "sales_and_paid" and sales:
        lines.append(f"Net sales were {sales}. Platform fees reduce payouts, and some sales are paid in a later month.")
        gap = facts.get("Expected minus matched credits for payout-date settlements")
        if gap and gap.value is not None:
            if gap.value:
                direction = "below" if gap.value > 0 else "above"
                difference = indian_value(abs(gap.value), gap.unit, section.currency)
                lines.append(f"Matched bank credits were {difference} {direction} expected.")
            else:
                lines.append("Matched bank credits equal the expected payouts.")
    issues = []
    for label, caption in (
        ("Expected amount with missing bank credit", "awaits bank confirmation"),
        ("Confirmed shortfall", "was paid short"),
        ("Confirmed excess", "was paid above the expected amount"),
        ("Pending expected payout", "is still pending"),
    ):
        if label in facts and facts[label].value and (value := amount(label)) and (
            not selected_status or selected_status[0] != label
        ):
            issues.append(f"{value} {caption}.")
    lines.extend(issues)
    unresolved = facts.get("Unresolved discrepancy settlements")
    if unresolved and unresolved.value:
        lines.append(f"Settlements needing more evidence — {_display(unresolved, section)}.")
    if status or view == "by_outlet":
        lines.extend(_rows(section, section.rows, labels=("Expected payout", "Verified bank credit", "Bank-verified credits"),
                           limit=preview_rows))
    if (issues or selected_status) and any(facts.get(label) and facts[label].value for label in (
        "Expected amount with missing bank credit", "Confirmed shortfall", "Confirmed excess",
    )):
        lines.append("Next step · Match the affected transfers against the platform remittance statements.")
    return lines


def _summary(section: ToolResult, call: ValidatedCall | None, question: str, preview_rows: int) -> list[str]:
    tool = call.tool if call else ""
    args = call.arguments if call else None
    view = getattr(args, "view", "")
    facts = {fact.label: fact for fact in section.facts}

    def amount(label: str) -> str:
        return _display(facts[label], section) if label in facts else "unavailable"

    if section.status == "empty":
        return [f"{section.title} · The workbook has no matching records for this selection."]
    if tool == "aggregator":
        return _payout(section, facts, question, view, getattr(args, "status", None), preview_rows)
    if tool == "sales":
        rows = _rows(section, section.rows, limit=preview_rows)
        if "Net sales" in facts:
            lines = [f"Net sales came to {amount('Net sales')}."]
            lines.extend(f"{fact.label} — {_display(fact, section)}" for fact in section.facts if fact.label != "Net sales")
            lines.append("Net sales reflect discounts and exclude GST.")
        else:
            lines = [section.title, *(f"{fact.label} — {_display(fact, section)}" for fact in section.facts), *rows]
        return lines
    if tool == "outlets":
        if getattr(args, "baseline", None):
            return [section.title, *(_rows(section, section.rows, labels=("Current net sales", "Baseline net sales", "Change"),
                                           limit=preview_rows) or ["No comparable outlet sales were available."])]
        ranked = tuple(row for row in section.rows if row.detail and row.detail.startswith("Rank "))
        lines = _rows(section, ranked, labels=tuple(
            fact.label for row in ranked[:1] for fact in row.facts if fact.label != "Net sales contribution"
        ), limit=preview_rows)
        if getattr(args, "leaders_only", False) and len(ranked) == 1 and ranked[0].facts:
            first = ranked[0]
            metric = first.facts[0]
            position = "led" if getattr(args, "order", "highest") == "highest" else "recorded the lowest result"
            return [f"{first.label} {position} by {metric.label.lower()}, with {_display(metric, section)}."]
        if getattr(args, "rank", None) and not ranked:
            return [f"No outlet holds rank {args.rank} in this selection."]
        if getattr(args, "rank", None):
            return [f"Outlet rank {args.rank}", *lines]
        return [section.title, *(lines or ["No outlet could be ranked for this selection."])]
    if tool == "payables":
        total = amount("Outstanding vendor balances")
        count = amount("Vendors with outstanding balances")
        lines = [f"The recorded balance owed to suppliers is {total} across {count} vendors."]
        if not getattr(args, "invoice_statuses", ()):
            lines.append("This includes unpaid and partially paid bills.")
        if re.search(r"\b(?:bank[- ]verified|bank confirmation|payment evidence|missing references?)\b", question, re.I):
            lines.append(f"Recorded payments — {amount('Recorded cumulative payments')}. "
                         f"Bank-verified payments — {amount('Bank-verified allocated payments')}.")
        return [*lines, *_rows(section, section.rows, labels=("Outstanding",), limit=preview_rows)]
    if tool == "ageing":
        amount_key, count_key = ("Overdue outstanding", "Overdue invoices")
        if "Amount meeting age threshold" in facts:
            amount_key, count_key = ("Amount meeting age threshold", "Invoices meeting age threshold")
        if view == "upcoming":
            lines = [f"{amount('Upcoming amount')} is due in the next {args.upcoming_days} days."]
        else:
            threshold = f"more than {args.more_than_days} days overdue" if amount_key.startswith("Amount meeting") else "overdue"
            lines = [f"{amount(amount_key)} is {threshold} across {amount(count_key)} invoices.",
                     "This is the unpaid portion of bills already past their due dates."]
        return [*lines, *_rows(section, section.rows, labels=("Outstanding", "Overdue"), limit=preview_rows)]
    if tool == "bank":
        flow_request = getattr(args, "direction", None) or re.search(
            r"\b(?:deposits?|withdrawals?|credits?|debits?|cash movements?|transactions?)\b", question, re.I
        )
        balance_request = re.search(r"\b(?:balance|balances|opening|closing)\b", question, re.I)
        lines = []
        if balance_request or not flow_request:
            labels = ("Opening balance",) if "opening" in question.casefold() and "closing" not in question.casefold() else (
                ("Opening balance", "Closing balance") if "opening" in question.casefold() else ("Closing balance",)
            )
            for row in section.rows[:preview_rows]:
                who = f"{row.label} · " if len(section.rows) > 1 else ""
                lines.extend(f"{who}{fact.label} — {_display(fact, section)}" for fact in row.facts if fact.label in labels)
        if flow_request or not lines:
            keys = {"credit": ("Posted credits",), "debit": ("Posted debits",)}.get(
                getattr(args, "direction", None), ("Posted credits", "Posted debits", "Net posted movement"),
            )
            lines.extend(f"{key} — {amount(key)}" for key in keys)
        if balance_request and (getattr(args, "direction", None) or getattr(args, "category", None)):
            lines.append("Balances cover the whole account. The movement figures use the requested filter.")
        return lines
    if tool == "tender_variance":
        variance = facts.get("Net variance")
        if variance and variance.value:
            direction = "short" if variance.value < 0 else "over"
            total = indian_value(variance.value.copy_abs() if isinstance(variance.value, Decimal) else abs(variance.value),
                                 variance.unit, section.currency)
            lead = f"Cash and UPI together were {direction} by {total}."
        else:
            lead = f"Net cash and UPI variance — {amount('Net variance')}."
        return [lead, f"Cash difference — {amount('Cash difference')}. UPI difference — {amount('UPI difference')}.",
                "These differences compare till entries with counted cash and recorded UPI receipts.",
                *_rows(section, section.rows, labels=("Net variance",), limit=preview_rows)]
    if tool == "cash_flow":
        condition = {
            "scheduled_and_overdue": "This scheduled projection includes in-period receipts and bills, plus overdue supplier bills paid on day one.",
            "pay_overdue_only": "This immediate payment-only scenario includes overdue supplier bills and excludes other receipts and payments.",
            "pay_payables": "This payment-only scenario pays the selected outstanding supplier balances on day one and excludes other receipts and payments.",
            "manual": "The projection uses the movements specified for this scenario.",
        }.get(getattr(args, "scenario", None), "It assumes scheduled payouts and bills arrive or are paid on their reported dates.")
        lines = [f"The scenario projects a closing bank balance of {amount('Simulated closing balance')}.",
                 f"It starts at {amount('Verified opening balance')} and includes "
                 f"{amount('Simulated inflows')} in receipts and {amount('Simulated outflows')} in payments.",
                 condition]
        lowest = facts.get("Minimum simulated daily balance")
        if lowest and lowest.value is not None and (
            lowest.value < 0 or re.search(r"\b(?:lowest|minimum|negative|shortfall|below)\b", question, re.I)
        ):
            lines.append(f"Lowest projected daily balance — {_display(lowest, section)}.")
            if lowest.value < 0:
                lines.append("Next step · Review payment dates before using this forecast.")
        return lines
    if tool == "verify":
        return [f"{amount('Checks matched')} of {amount('Checks run')} workbook checks matched. "
                f"Integrity issues found — {amount('Integrity failures')}."]
    if tool == "source":
        missing = facts.get("Rows missing")
        lines = [f"Workbook rows found — {amount('Rows found')}."]
        if missing and missing.value:
            lines.append(f"Rows unavailable — {_display(missing, section)}.")
        return lines
    return [section.title, *(f"{fact.label} — {_display(fact, section)}" for fact in section.facts),
            *_rows(section, section.rows, limit=preview_rows)]


_PAGINATION = re.compile(r"Showing (\d+) of (\d+) rows at offset \d+\. Totals use the full selected cohort\.")


def _detail_pages(answer: Answer, page_size: int) -> tuple[tuple[str, ...], ...]:
    pages = []
    for section in answer.sections:
        total = len(section.rows)
        assumptions = tuple(
            _PAGINATION.sub(r"This view includes \1 of \2 matching rows. Totals use the full selection.", note)
            for note in section.assumptions
        )
        for start in range(0, max(total, 1), page_size):
            rows = section.rows[start:start + page_size]
            title = section.title
            if total > page_size:
                title = f"{title} · rows {start + 1}–{start + len(rows)} of {total}"
            detail = section.model_copy(update={
                "title": title, "rows": rows, "facts": section.facts if start == 0 else (),
                "methodology": section.methodology if start == 0 else "",
                "warnings": section.warnings if start == 0 else (), "assumptions": assumptions if start == 0 else (),
            })
            rendered = render_answer(Answer(status="answered", sections=(detail,), show_evidence=True),
                                     format_value=indian_value)
            pages.append(split_message(rendered))
    return tuple(pages)


def format_evidence(answer: Answer, calls: tuple[ValidatedCall, ...] = ()) -> tuple[str, ...]:
    lines = ["Workbook evidence for the latest verified answer"]
    found = False
    for index, section in enumerate(answer.sections):
        refs = _refs((*section.evidence, *(ref for row in section.rows for ref in row.evidence)))
        if refs:
            found = True
            lines.extend((section.title, _period(section, calls[index] if index < len(calls) else None), refs))
    if not found:
        lines.append("No workbook references were returned for this selection.")
    return split_message("\n".join(_safe(line).replace("\n", " ") for line in lines if line))


def _summary_citations(section: ToolResult, call: ValidatedCall | None, expanded: bool, preview_rows: int) -> str:
    preferred = []
    if call and call.tool == "aggregator":
        for status in ("missing bank credit", "short payment", "excess payment", "unresolved discrepancy"):
            relevant = next((row for row in section.rows if row.detail and row.detail.startswith(status) and row.evidence), None)
            if relevant:
                preferred.append(relevant.evidence[0])
    elif call and call.tool == "outlets":
        ranked = next((row for row in section.rows if row.evidence), None)
        if ranked:
            preferred.append(ranked.evidence[0])
    refs = (*preferred, *section.evidence)
    if expanded:
        refs += tuple(ref for row in section.rows[:preview_rows] for ref in row.evidence)
    return _refs(refs, limit=4 if expanded else 2)


def format_response(answer: Answer, *, calls: tuple[ValidatedCall, ...] = (), question: str = "",
                    transcript: str | None = None, preview_rows: int = 3, page_size: int = 12) -> TelegramReply:
    if not 1 <= preview_rows <= 10 or not 1 <= page_size <= 50:
        raise ValueError("Telegram report page sizes are outside the supported range.")
    blocks = [f"Heard · {_safe(transcript)}"] if transcript else []
    if answer.message and (not answer.sections or answer.status == "partial"):
        blocks.append(_safe(answer.message))
    for index, section in enumerate(answer.sections):
        call = calls[index] if index < len(calls) else None
        lines = _summary(section, call, question, preview_rows)
        period = _period(section, call)
        if period:
            lines.append(period)
        scope = tuple(dict.fromkeys(label for field, values in section.filters
                                    if field in {"outlets", "vendors", "channels", "vendor_categories", "invoice_categories"}
                                    for label in values))
        if scope:
            names = ", ".join(scope[:3]) + (f" and {len(scope) - 3} more" if len(scope) > 3 else "")
            lines.append(f"Scope · {names}")
        caveats = []
        for warning in section.warnings:
            if section.status == "empty" and "no matching" in warning.casefold():
                continue
            caveats.append(_CAVEATS.get(warning, warning))
        if call and call.tool == "aggregator" and any("awaits bank confirmation" in line for line in lines):
            caveats = [note for note in caveats if note not in {
                "Bank statements confirm only some settlements.", "Some payouts still need reconciliation.",
            }]
        lines.extend(dict.fromkeys(caveats))
        expanded = answer.show_evidence and bool(re.search(r"\b(?:evidence|citations?|sources?)\b", question, re.I))
        source = _summary_citations(section, call, expanded, preview_rows)
        if source:
            lines.append(f"Workbook evidence · {source}")
        blocks.append("\n".join(_safe(line).replace("\n", " ") for line in lines))
    detail_pages = _detail_pages(answer, page_size)
    if detail_pages:
        blocks.append("Use /details for the full breakdown or ask for the supporting evidence.")
    return TelegramReply(split_message("\n\n".join(blocks)), detail_pages)
