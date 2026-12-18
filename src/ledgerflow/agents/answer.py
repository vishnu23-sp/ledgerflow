"""Build and render financial answers from validated tool facts."""

from collections.abc import Callable
from decimal import Decimal
from typing import Literal
from unicodedata import category

from pydantic import ValidationError

from ledgerflow.agents.contracts import Contract, ToolResult


class Answer(Contract):
    status: Literal["answered", "partial", "clarification", "unsupported", "unavailable", "error"]
    message: str = ""
    sections: tuple[ToolResult, ...] = ()
    show_evidence: bool = False


CLARIFICATIONS = {
    "dates": "Which financial reporting dates should I use?",
    "date_basis": "Should I use sales dates, settlement periods, payout dates, or bank posting dates?",
    "entities": "Which outlet or vendor do you mean? Please supply its full name or code.",
    "metric": "Which financial measure and period would you like me to check?",
    "scenario": "Please specify the scenario assumptions, including exact numeric amounts for any manual events.",
    "source": "Please supply the worksheet and row, or repeat the financial question with the evidence request.",
    "snapshot": "The workbook provides one payable snapshot. Please use its reporting date for recorded balances.",
    "limit": "This request exceeds the report execution budget. Keep the main metrics and one comparison period, "
             "or omit the transaction audit or independent workbook controls.",
    "dependencies": "I could not establish the order of the requested operations. Please identify which result the next operation should use.",
    "objectives": "I could not verify a plan covering all of the requested financial sections. "
                  "Please specify the measures and period for any section that needs a separate result.",
    "reference": "Which earlier report or selection should I use? Please restate the metric, dates, or entities.",
    "platform": "Which delivery platform should I use? Specify Zomato, Swiggy, or both.",
    "filters": "Please state the amount or measure you want and the month or date range. "
               "Include the outlet, supplier, or platform if you want to narrow the report.",
}

UNSUPPORTED = {
    "profit": "The workbook does not establish complete outlet-level expense allocations. Outlet profit cannot be calculated reliably.",
    "restricted": "This agent is limited to read-only financial reports and workbook citations.",
    "outside_scope": "This question is outside the available financial reports.",
}


def invalid_arguments_message(error: ValidationError) -> str:
    """Describe checked field categories without showing model inputs or schema internals."""
    fields = {name for item in error.errors(include_input=False, include_context=False, include_url=False)
              for name in item["loc"] if isinstance(name, str)}
    for keys, reason in (
        ({"period", "baseline", "as_of", "start", "end", "month", "year"}, "dates"),
        ({"vendors", "outlets", "channels", "account"}, "entities"),
        ({"platforms"}, "platform"),
        ({"events", "scenario", "amount", "days"}, "scenario"),
        ({"references", "worksheet", "row"}, "source"),
        ({"metric", "metrics", "group", "group_by"}, "metric"),
    ):
        if keys & fields:
            return CLARIFICATIONS[reason]
    return CLARIFICATIONS["filters"]


def compose(results: tuple[ToolResult, ...], show_evidence: bool) -> Answer:
    if any(result.status == "failed" for result in results):
        return Answer(status="error", message="A financial tool could not read the data. Please try again.")
    if any(result.verification == "verification_failed" for result in results):
        return Answer(status="error", message="Independent verification found a difference. Review the financial controls before using this result.")
    if any(result.status == "invalid" for result in results):
        return Answer(status="clarification", message=CLARIFICATIONS["filters"])
    unavailable = next((result for result in results if result.status == "unavailable"), None)
    if unavailable:
        return Answer(status="unavailable", message=(
            f"The requested period {unavailable.start} to {unavailable.end} is outside "
            f"workbook coverage ending {unavailable.cutoff}."
        ))
    message = "No matching financial records." if results and all(item.status == "empty" for item in results) else ""
    return Answer(status="answered", message=message, sections=results, show_evidence=show_evidence)


def validate_answer(answer: Answer, results: tuple[ToolResult, ...], show_evidence: bool) -> bool:
    """Reject any added, changed or omitted claim, including dates, warnings and citations."""
    return answer == compose(results, show_evidence)


def _value(value: Decimal | int | None, unit: str, currency: str | None) -> str:
    if value is None:
        return "unavailable"
    if unit == "count":
        return f"{value:,}"
    digits = format(value, ",f")
    whole, separator, fraction = digits.partition(".")
    digits = whole + "." + (fraction.rstrip("0") if separator else "").ljust(2, "0")
    if unit == "percent":
        return digits + "%"
    prefix = "₹" if currency == "INR" else f"{currency} " if currency else ""
    return f"−{prefix}{digits[1:]}" if digits.startswith("-") else prefix + digits


def _lines(section: ToolResult, show_evidence: bool, format_value, *, lead_with_facts: bool = False) -> list[str]:
    lines = [section.title]
    facts = [f"- {fact.label} — {format_value(fact.value, fact.unit, section.currency)}" for fact in section.facts]
    if lead_with_facts:
        lines.extend(facts)
    if section.start and section.end:
        lines.append(f"Period {section.start} to {section.end}")
    if section.cutoff:
        lines.append(f"Workbook cutoff {section.cutoff}")
    visible_filters = {"outlets", "vendors", "channels", "platforms", "vendor_categories",
                       "invoice_categories", "date_basis", "direction", "category"}
    lines.extend(f"{field.replace('_', ' ').capitalize()} — {', '.join(values)}"
                 for field, values in section.filters if values and field in visible_filters)
    lines.append(f"Source records {section.record_count:,} · {section.verification.replace('_', ' ')}")
    if section.status == "empty":
        lines.append("No matching source records for this section.")
    if not lead_with_facts:
        lines.extend(facts)
    for row in section.rows:
        values = ", ".join(f"{fact.label} {format_value(fact.value, fact.unit, section.currency)}" for fact in row.facts)
        line = " · ".join(part for part in (row.label, row.detail, values) if part)
        if show_evidence and row.evidence:
            line += " [" + ", ".join(f"{ref.worksheet}!{ref.row}" for ref in row.evidence) + "]"
        lines.append(f"- {line}")
    if section.methodology:
        lines.append(section.methodology)
    lines.extend(f"Review — {warning}" for warning in section.warnings)
    lines.extend(f"Context — {assumption}" for assumption in section.assumptions)
    if section.evidence:
        sample = section.evidence if show_evidence else section.evidence[:2]
        citations = ", ".join(f"{ref.worksheet}!{ref.row}" for ref in sample)
        lines.append(f"Workbook evidence ({len(sample)} of {section.evidence_count} source rows) — {citations}")
    return lines


def render_answer(answer: Answer, *,
                  format_value: Callable[[Decimal | int | None, str, str | None], str] = _value,
                  lead_with_facts: bool = False) -> str:
    components = [answer.message] if answer.message else []
    components.extend("\n".join("".join(char if category(char) not in {"Cc", "Cf"} else " "
                                         for char in line) for line in _lines(
                                             section, answer.show_evidence, format_value, lead_with_facts=lead_with_facts
                                         ))
                      for section in answer.sections)
    return "\n\n".join(components)
