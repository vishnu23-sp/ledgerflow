"""Verify, render and optionally retain a financial document."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter, time

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from reportlab.platypus.doctemplate import LayoutError

from ledgerflow.agents.answer import Answer, compose
from ledgerflow.agents.contracts import ToolResult
from ledgerflow.agents.intent import ValidatedCall
from ledgerflow.agents.tools import ToolRegistry, document_projection
from ledgerflow.finance.common import money_sum
from ledgerflow.reports.charts import chart_image
from ledgerflow.reports.content import construct_report
from ledgerflow.reports.evidence import compress_evidence, expand_evidence
from ledgerflow.reports.intent import ReportMode, report_mode
from ledgerflow.reports.models import FinancialReport
from ledgerflow.reports.pdf import render_pdf


class ReportError(ValueError):
    pass


class ReportSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    max_bytes: int = Field(10_000_000, ge=1024, le=50_000_000, validation_alias="REPORT_MAX_BYTES")
    retention_hours: int = Field(0, ge=0, le=24 * 30, validation_alias="REPORT_RETENTION_HOURS")
    output_dir: Path = Field(Path("outputs/reports"), validation_alias="REPORT_OUTPUT_DIR")


_FILENAME = re.compile(r"ledgerflow-[a-z0-9-]+-[0-9a-f]{32}\.pdf")


@dataclass(frozen=True)
class ReportMetrics:
    construction_ms: float
    chart_ms: float
    rendering_ms: float
    validation_ms: float
    total_ms: float
    bytes: int


@dataclass(frozen=True)
class ReportArtifact:
    content: FinancialReport
    pdf: bytes
    metrics: ReportMetrics

    @property
    def filename(self) -> str:
        section = self.content.sections[0]
        topic = section.capability.replace("_", "-") if len(self.content.sections) == 1 else "financial-analysis"
        scope = self.content.period
        dates = f"{scope.start}-to-{scope.end}" if scope else f"as-of-{self.content.cutoff}"
        value = f"ledgerflow-{topic}-{dates}-{self.content.identifier.hex}.pdf"
        if not _FILENAME.fullmatch(value):
            raise ReportError("The report could not be assigned a safe filename.")
        return value


def _scope_matches(previous: ToolResult, fresh: ToolResult) -> bool:
    if any(getattr(previous, field) != getattr(fresh, field) for field in (
        "title", "status", "workbook_id", "currency", "start", "end", "baseline_start", "baseline_end", "account_scope",
        "cutoff", "filters", "record_count",
        "warnings", "verification", "evidence_count",
    )):
        return False
    current_rows = {(row.label, row.detail, fact) for row in fresh.rows for fact in row.facts}
    previous_rows = {(row.label, row.detail, fact) for row in previous.rows for fact in row.facts}
    return (set(previous.facts) <= set(fresh.facts) and previous_rows <= current_rows
            and set(previous.evidence) <= set(fresh.evidence))


class Reports:
    def __init__(self, registry: ToolRegistry, settings: ReportSettings | None = None):
        self.registry = registry
        self.settings = settings if settings is not None else ReportSettings()

    def expand(self, answer: Answer, calls: tuple[ValidatedCall, ...], question: str, mode: ReportMode | None = None) -> Answer:
        """Reuse a complete result, or replay only compact sections from typed scope without planning again."""
        if len(answer.sections) != len(calls) or answer.status != "answered":
            raise ReportError("Ask a financial question first so I can export a verified report.")
        sections = []
        presentation = mode or report_mode(question)
        with document_projection(bool(re.search(r"\b(?:top|first|last|next|limit(?: to)?)\s+\d+\b", question, re.I)),
                                 mode=presentation):
            for prior, call in zip(answer.sections, calls, strict=True):
                compact = prior.evidence_count != len(prior.evidence) or any(
                    note.startswith("Showing ") for note in prior.assumptions
                ) or (prior.status == "ok" and (presentation == "audit"
                    or presentation == "detailed" and call.tool in {"sales", "tender_variance"}
                    or call.tool in {"cash_flow", "bank", "source", "ageing", "payables", "aggregator"}))
                if not compact:
                    sections.append(prior)
                    continue
                fresh = self.registry.invoke(call.tool, call.arguments.model_dump())
                if not _scope_matches(prior, fresh):
                    raise ReportError("The earlier answer could not be verified against the current workbook. Please ask the question again.")
                sections.append(fresh)
        return compose(tuple(sections), answer.show_evidence)

    def validate(self, report: FinancialReport, answer: Answer, calls: tuple[ValidatedCall, ...], question: str) -> None:
        for result in answer.sections:
            if (result.status not in {"ok", "empty"} or result.verification in {"unavailable", "verification_failed"}
                    or len(set(result.evidence)) != result.evidence_count):
                raise ReportError("The report is missing verified financial data or workbook evidence.")
        if any(expand_evidence(compress_evidence(result.evidence)) != set(result.evidence) for result in answer.sections):
            raise ReportError("Compressed workbook evidence did not match its source rows.")
        if report.mode == "audit":
            for call, result in zip(calls, answer.sections, strict=True):
                if call.tool != "bank" or result.status == "empty":
                    continue
                records = tuple(row for row in result.rows if row.document_role == "transaction")
                coordinates = {ref for row in records for ref in row.evidence}
                totals = {fact.label: fact.value for fact in result.facts}
                if (len(records) != result.record_count or len(coordinates) != len(records)
                        or any(len(row.evidence) != 1 for row in records)
                        or not coordinates <= set(result.evidence)):
                    raise ReportError("Bank audit records are incomplete or contain duplicate source rows.")
                for label, summary in (("Posted credit", "Posted credits"), ("Posted debit", "Posted debits")):
                    values = [fact.value for row in records for fact in row.facts if fact.label == label and fact.value is not None]
                    if totals[summary] is not None and money_sum(values) != totals[summary]:
                        raise ReportError("Bank audit movement amounts did not match the verified totals.")
        expected = construct_report(answer, calls, question, identifier=report.identifier, generated_at=report.generated_at,
                                    mode=report.mode, source_request_id=report.source_request_id,
                                    delivery_request_id=report.delivery_request_id)
        if (report != expected or not self.registry.validate_sources(answer.sections) or
                not self.registry.validate_result_scope(tuple((call.tool, call.arguments) for call in calls), answer.sections)):
            raise ReportError("The report did not match verified financial facts, scope, or source evidence.")

    def make(self, answer: Answer, calls: tuple[ValidatedCall, ...], question: str,
             mode: ReportMode | None = None, *, source_request_id: str | None = None,
             delivery_request_id: str | None = None, progress: Callable[[str], None] | None = None) -> ReportArtifact:
        started = perf_counter()
        if progress:
            progress("report_content")
        report = construct_report(answer, calls, question, mode=mode, source_request_id=source_request_id,
                                  delivery_request_id=delivery_request_id)
        built = perf_counter()
        if progress:
            progress("report_verification")
        self.validate(report, answer, calls, question)
        validated = perf_counter()
        with ExitStack() as stack:
            if progress:
                progress("pdf_charts")
            images = []
            for section in report.sections:
                for chart in section.charts:
                    image, aspect = chart_image(chart)
                    stack.enter_context(image)
                    images.append((image, aspect))
            charted = perf_counter()
            if progress:
                progress("pdf_render")
            try:
                pdf = render_pdf(report, tuple(images))
            except LayoutError as error:
                raise ReportError("The PDF layout could not fit the selected records. Please narrow the report.") from error
        if progress:
            progress("pdf_validation")
        if len(pdf) > self.settings.max_bytes:
            raise ReportError("The report exceeds the document size limit. Please narrow the reporting period or filters.")
        if not pdf.startswith(b"%PDF-") or not pdf.rstrip().endswith(b"%%EOF"):
            raise ReportError("The PDF could not be verified. Please try again.")
        rendered = perf_counter()
        return ReportArtifact(report, pdf, ReportMetrics(
            (built - started) * 1000, (charted - validated) * 1000, (rendered - charted) * 1000,
            (validated - built) * 1000, (rendered - started) * 1000, len(pdf),
        ))

    def archive(self, artifact: ReportArtifact) -> Path | None:
        """Retain successful deliveries only, in a bounded local directory when explicitly enabled."""
        if not self.settings.retention_hours:
            return None
        root = Path("outputs").absolute()
        directory = self.settings.output_dir.resolve()
        if root != root.resolve() or not directory.is_relative_to(root) or directory == root:
            raise ReportError("Reports must be retained under the local outputs directory.")
        directory.mkdir(parents=True, exist_ok=True)
        cutoff = time() - self.settings.retention_hours * 3600
        for candidate in directory.iterdir():
            if _FILENAME.fullmatch(candidate.name) and not candidate.is_symlink() and candidate.is_file():
                if candidate.stat().st_mtime < cutoff:
                    candidate.unlink(missing_ok=True)
        target = directory / artifact.filename
        # Exclusive creation also refuses a pre-existing symlink and protects concurrent exports.
        with target.open("xb") as stream:
            try:
                stream.write(artifact.pdf)
            except OSError:
                stream.close()
                target.unlink(missing_ok=True)
                raise
        return target
