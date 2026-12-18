"""Report content shared by renderers and future investigation producers."""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, model_validator

from ledgerflow.agents.contracts import Contract, Fact, ToolResult
from ledgerflow.reports.intent import ReportMode


class Dates(Contract):
    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self) -> "Dates":
        if self.end < self.start:
            raise ValueError("The report period is reversed.")
        return self


class ChartSeries(Contract):
    label: str
    values: tuple[Decimal, ...]


class Chart(Contract):
    title: str
    kind: Literal["bars", "horizontal", "line", "waterfall"]
    labels: tuple[str, ...] = Field(min_length=1)
    series: tuple[ChartSeries, ...] = Field(min_length=1, max_length=3)
    unit: Literal["money", "count", "percent"]
    currency: str | None
    note: str = ""

    @model_validator(mode="after")
    def dimensions(self) -> "Chart":
        if len(self.labels) * len(self.series) < 2 or any(len(series.values) != len(self.labels) for series in self.series):
            raise ValueError("Each chart category needs a verified observation in every series.")
        return self


class Finding(Contract):
    category: Literal["confirmed discrepancy", "missing evidence", "pending payment", "review"]
    text: str
    action: str = ""


class ReportSection(Contract):
    capability: str
    objective: str | None = None
    result: ToolResult
    comparison: Dates | None = None
    summary: tuple[str, ...] = Field(min_length=1)
    findings: tuple[Finding, ...] = ()
    charts: tuple[Chart, ...] = ()
    kpis: tuple[Fact, ...] = ()
    methodology: str = ""
    assumptions: tuple[str, ...] = ()
    preserve_rows: bool = False


class FinancialReport(Contract):
    identifier: UUID
    title: str = Field(min_length=1, max_length=180)
    question: str = Field(min_length=1, max_length=2000)
    generated_at: AwareDatetime
    cutoff: date
    mode: ReportMode = "executive"
    source_request_id: str | None = None
    delivery_request_id: str | None = None
    period: Dates | None = None
    sections: tuple[ReportSection, ...] = Field(min_length=1)

    @property
    def scope(self) -> str:
        if self.period:
            return f"{self.period.start} to {self.period.end}"
        return f"as of {self.cutoff}"
