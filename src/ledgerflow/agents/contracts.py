"""Typed planning, date and financial presentation contracts."""

from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ledgerflow.finance.common import DateRange, month_period


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True,
                              hide_input_in_errors=True)


Label = Annotated[str, StringConstraints(min_length=1, max_length=100, strip_whitespace=True)]
Labels = Annotated[tuple[Label, ...], Field(max_length=10)]


class ReportingContext(Contract):
    start: date | None
    cutoff: date
    workbook_id: str | None = None

    @property
    def reference_date(self) -> date:
        return self.cutoff + timedelta(days=1) if self.cutoff < date.max else self.cutoff


RELATIVE_PERIODS = {
    "today": "today", "yesterday": "yesterday", "this week": "this_week", "last week": "last_week",
    "this month": "this_month", "last month": "last_month", "next seven days": "next_seven_days",
    "next 7 days": "next_seven_days",
}
RELATIVE_PERIOD_PATTERN = re.compile(r"\b(?:"
    + "|".join(map(re.escape, RELATIVE_PERIODS)) + r")\b", re.I)


class Period(Contract):
    kind: Literal["dates", "month", "last_month", "latest_complete_month", "today", "yesterday",
                  "this_week", "last_week", "this_month", "next_seven_days"]
    start: date | None = None
    end: date | None = None
    month: int | None = Field(None, ge=1, le=12)
    year: int | None = Field(None, ge=1900, le=9998)

    @model_validator(mode="before")
    @classmethod
    def compact_month(cls, value):
        if isinstance(value, str):
            if match := re.fullmatch(r"([0-9]{4})-(0[1-9]|1[0-2])", value):
                return {"kind": "month", "year": int(match[1]), "month": int(match[2])}
            kind = value.strip().casefold().replace(" ", "_")
            kind = RELATIVE_PERIODS.get(value.strip().casefold(), kind)
            if kind in {*RELATIVE_PERIODS.values(), "latest_complete_month"}:
                return {"kind": kind}
        return value

    @model_validator(mode="after")
    def check_fields(self) -> "Period":
        supplied = {field for field in ("start", "end", "month", "year")
                    if getattr(self, field) is not None}
        if self.kind == "dates" and supplied == {"start", "end"} and self.start <= self.end:
            return self
        if self.kind == "month" and "month" in supplied and supplied <= {"month", "year"}:
            return self
        if self.kind in {*RELATIVE_PERIODS.values(), "latest_complete_month"} and not supplied:
            return self
        raise ValueError("Specify ordered dates, a calendar month, or a relative month.")

    def resolve(self, context: ReportingContext) -> tuple[DateRange, tuple[str, ...]]:
        if self.kind == "dates":
            assert self.start is not None and self.end is not None
            return DateRange(self.start, self.end), ()
        if self.kind == "month":
            assert self.month is not None
            period = month_period(self.year or context.cutoff.year, self.month)
            assumptions = () if self.year else ("The month uses the workbook reporting year.",)
            return period, assumptions
        if self.kind in {"today", "yesterday", "this_week", "last_week", "this_month", "next_seven_days"}:
            reference = context.reference_date
            if self.kind == "this_month":
                period = month_period(reference.year, reference.month)
            elif self.kind in {"this_week", "last_week"}:
                monday = reference - timedelta(days=reference.weekday() + (7 if self.kind == "last_week" else 0))
                period = DateRange(monday, monday + timedelta(days=6))
            else:
                first = reference - timedelta(days=int(self.kind == "yesterday"))
                period = DateRange(first, first + timedelta(days=6 if self.kind == "next_seven_days" else 0))
            return period, (f"{self.kind.replace('_', ' ').capitalize()} uses the dataset reference date "
                            f"{reference} and resolves to {period.start} through {period.end}.",)
        reference = context.reference_date if self.kind == "last_month" else context.cutoff
        complete = reference.day == monthrange(reference.year, reference.month)[1]
        if self.kind == "last_month" or not complete:
            reference = reference.replace(day=1) - timedelta(days=1)
        period = month_period(reference.year, reference.month)
        assumption = (
            f"'Last month' is the previous calendar month relative to {context.reference_date}, "
            "the dataset reference date immediately after the workbook cutoff."
            if self.kind == "last_month" else
            "The latest complete calendar month is relative to the workbook cutoff."
        )
        return period, (assumption,)


class Citation(Contract):
    worksheet: Label
    row: int = Field(ge=1, le=1_048_576)


class Fact(Contract):
    label: Label
    value: Decimal | int | None
    unit: Literal["money", "count", "percent"] = "money"

    @model_validator(mode="after")
    def finite_value(self) -> "Fact":
        if isinstance(self.value, Decimal) and not self.value.is_finite():
            raise ValueError("A financial value must be finite.")
        if self.unit == "count" and self.value is not None and not isinstance(self.value, int):
            raise ValueError("Counts must be integer values.")
        return self


class ResultRow(Contract):
    label: Label
    facts: tuple[Fact, ...] = ()
    evidence: tuple[Citation, ...] = ()
    detail: str | None = Field(None, max_length=240)
    document_role: str = ""
    attributes: tuple[tuple[str, str], ...] = ()
    not_applicable: tuple[str, ...] = ()


class ToolResult(Contract):
    status: Literal["ok", "empty", "unavailable", "invalid", "failed"]
    title: Label
    currency: str | None = None
    workbook_id: str | None = None
    cutoff: date | None = None
    start: date | None = None
    end: date | None = None
    baseline_start: date | None = None
    baseline_end: date | None = None
    account_scope: str | None = None
    filters: tuple[tuple[str, tuple[str, ...]], ...] = ()
    record_count: int = 0
    facts: tuple[Fact, ...] = ()
    rows: tuple[ResultRow, ...] = ()
    evidence: tuple[Citation, ...] = ()
    evidence_count: int = 0
    data_sources: tuple[str, ...] = ()
    methodology: str = ""
    warnings: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    verification: str = "unavailable"
