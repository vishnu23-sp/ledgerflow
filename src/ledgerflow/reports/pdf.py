"""Render a verified financial report as an A4 LedgerFlow document."""

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
from threading import Lock
from unicodedata import category

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, LongTable, Paragraph, SimpleDocTemplate, Table, TableStyle

from ledgerflow.presentation import indian_value
from ledgerflow.reports.charts import GREEN, NAVY, RED
from ledgerflow.reports.content import metric_label, period_name
from ledgerflow.reports.evidence import compress_evidence
from ledgerflow.reports.models import FinancialReport


_FONT = "LedgerFlowSans"
_BOLD = "LedgerFlowSans-Bold"
_FONT_LOCK = Lock()
_MARGIN = 42
_WIDTH = A4[0] - 2 * _MARGIN


@lru_cache(maxsize=1)
def _register_fonts() -> None:
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont(_FONT, str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(_BOLD, str(fonts / "DejaVuSans-Bold.ttf")))


def _text(value: str) -> str:
    cleaned = "".join(" " if category(ch) in {"Cc", "Cf"} else ch for ch in value)
    return escape(cleaned.replace("–", "-").replace("—", "-"))


def _number(fact, currency: str | None) -> str:
    value = fact.value
    if fact.unit == "percent" and value is not None:
        value = Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return indian_value(value, fact.unit, currency)


def render_pdf(report: FinancialReport, images: tuple[tuple[BytesIO, float], ...]) -> bytes:
    with _FONT_LOCK:
        _register_fonts()
    body = ParagraphStyle("body", fontName=_FONT, fontSize=9.5, leading=13, textColor=NAVY, spaceAfter=5,
                          splitLongWords=True)
    title = ParagraphStyle("title", parent=body, fontName=_BOLD, fontSize=22, leading=26, spaceAfter=9)
    heading = ParagraphStyle("heading", parent=body, fontName=_BOLD, fontSize=14, leading=18, spaceBefore=14,
                             spaceAfter=8, keepWithNext=True)
    subhead = ParagraphStyle("subhead", parent=body, fontName=_BOLD, fontSize=10, spaceBefore=8, keepWithNext=True)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=11, spaceAfter=0)
    number = ParagraphStyle("number", parent=cell, alignment=TA_RIGHT)
    th = ParagraphStyle("table header", parent=cell, fontName=_BOLD, textColor=colors.white)
    notes = ParagraphStyle("note", parent=body, fontSize=8, leading=11, textColor="#42546A")
    verified = ParagraphStyle("verified", parent=notes, textColor=GREEN)
    table_title = ParagraphStyle("table title", parent=subhead, keepWithNext=False)
    card_value = ParagraphStyle("KPI value", parent=body, fontName=_BOLD, fontSize=14, leading=18, spaceAfter=0)
    card_label = ParagraphStyle("KPI label", parent=notes, fontName=_BOLD, spaceAfter=3)

    def p(value: str, style=body) -> Paragraph:
        return Paragraph(_text(value), style)

    def table(headers, rows, widths, numeric=()) -> LongTable:
        data = [[p(label, th) for label in headers]]
        data.extend([p(str(value), number if index in numeric else cell) for index, value in enumerate(row)] for row in rows)
        block = LongTable(data, colWidths=widths, repeatRows=1, splitByRow=True, splitInRow=True, hAlign="LEFT")
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), (colors.white, colors.HexColor("#F3F6FA"))),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LINEBELOW", (0, -1), (-1, -1), .4, colors.HexColor("#CED8E4")),
        ]))
        block.spaceAfter = 8
        return block

    def footer(canvas, doc):
        if doc.page == 1:
            canvas.setSubject(f"LedgerFlow {report.scope} · report {report.identifier}")
            canvas.setKeywords([value for value in (report.source_request_id, report.delivery_request_id) if value])
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#CED8E4"))
        canvas.line(_MARGIN, 44, A4[0] - _MARGIN, 44)
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.setFont(_BOLD, 8)
        canvas.drawString(_MARGIN, A4[1] - 35, "LedgerFlow")
        canvas.setFont(_FONT, 7)
        canvas.drawString(_MARGIN, 29, f"Report {report.identifier}")
        canvas.drawRightString(A4[0] - _MARGIN, 29, f"Page {doc.page}")
        canvas.restoreState()

    def cards(section):
        blocks = []
        for offset in range(0, len(section.kpis), 3):
            row = [[p(metric_label(fact.label, section), card_label), p(_number(fact, section.result.currency), card_value)]
                   for fact in section.kpis[offset:offset+3]]
            grid = Table([row], colWidths=[_WIDTH / 3] * len(row), hAlign="LEFT", spaceAfter=4)
            grid.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECF2F8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEAFTER", (0, 0), (-1, -1), 3, colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            blocks.append(grid)
        return blocks

    def evidence_blocks(section):
        result = section.result
        movement_refs = {ref for row in result.rows if row.document_role == "day" for ref in row.evidence}
        buckets = (("Opening balance and supporting controls", set(result.evidence) - movement_refs),
                   ("Scenario movements", movement_refs)) if movement_refs else (("Source rows", result.evidence),)
        if not result.evidence:
            return [KeepTogether([p("Workbook evidence appendix", subhead), p("No workbook rows match this selection.", notes)])]
        output = []
        for label, refs in buckets:
            if not refs:
                continue
            entries, sampled = [], False
            for block in compress_evidence(refs):
                tokens = block.tokens
                if report.mode == "executive" and len(tokens) > 8:
                    tokens, sampled = tokens[:8], True
                for start in range(0, len(tokens), 20):
                    entries.append((block.sheet + "!", block.count if start == 0 else "", ", ".join(tokens[start:start + 20])))
            group = [p("Workbook evidence appendix", subhead)] if not output else []
            group.extend((p(f"{label} · {len(refs):,} workbook rows", table_title),
                          table(("Worksheet", "Rows", "Excel rows"), entries,
                                (_WIDTH * .26, _WIDTH * .11, _WIDTH * .63), (1,))))
            if sampled:
                group.append(p("Citation sample. The detailed or audit report includes all verified rows.", notes))
            if len(entries) <= 6:
                output.append(KeepTogether(group))
            else:
                output.extend((CondPageBreak(95), *group))
        return output

    story = [p(report.title, title), p(f"{report.mode.capitalize()} report · {report.scope} · Workbook cutoff {report.cutoff}", notes),
             p(f"Generated {report.generated_at:%d %b %Y %H:%M %Z}", notes), p(report.question, body)]
    chart_images = iter(images)
    for section in report.sections:
        result = section.result
        story.append(p(result.title if len(report.sections) > 1 else "Executive summary", heading))
        if len(report.sections) > 1 and section.objective:
            story.append(p(section.objective, notes))
        story.extend(cards(section))
        shows = {_number(fact, result.currency) for fact in section.kpis if fact.value is not None}
        story.extend(p(line) for line in section.summary if not (
            " - " in line and any(line.endswith(value) for value in shows) and section.capability != "verify"
        ))
        if result.start and result.end and len(report.sections) > 1:
            story.append(p(f"Period {period_name(result.start, result.end)}", notes))
        if section.comparison and len(report.sections) > 1:
            story.append(p(f"Comparison period {period_name(section.comparison.start, section.comparison.end)}", notes))
        story.append(p(f"Verification status: {result.verification.replace('_', ' ')}. "
                       f"Contributing records {result.record_count:,}.",
                       verified if result.verification in {"independently_verified", "source_backed"} else notes))
        for name, values in result.filters:
            if values:
                value = ", ".join(values) if name != "account" else "Selected workbook account"
                story.append(p(f"{name.replace('_', ' ').capitalize()} - {value.replace('_', ' ') if name == 'date_basis' else value}", notes))
        if section.findings:
            story.append(p("Findings and recommended actions", subhead))
            for finding in section.findings:
                shade = RED if finding.category == "confirmed discrepancy" else ("#805021" if finding.category == "missing evidence" else NAVY)
                style = ParagraphStyle("finding", parent=body, textColor=shade)
                finding_blocks = [p(f"{finding.category.capitalize()} - {finding.text}", style)]
                if finding.action:
                    finding_blocks.append(p(finding.action, notes))
                story.append(KeepTogether(finding_blocks))
        assumptions = getattr(section, "assumptions", None)
        if assumptions is None:
            # Older report sections kept these notes only on the verified result.
            assumptions = tuple(note for note in result.assumptions if " at offset " not in note)
        if assumptions:
            story.append(KeepTogether([p("Assumptions and limitations", subhead),
                                       *(p(note, notes) for note in assumptions)]))
        for chart in section.charts:
            image, aspect = next(chart_images)
            chart_width = min(_WIDTH, (174 if chart.kind != "horizontal" and len(chart.labels) <= 4 else 210) / aspect)
            block = [p(chart.title, subhead), Image(image, width=chart_width, height=chart_width * aspect, hAlign="LEFT")]
            if chart.note:
                block.append(p(chart.note, notes))
            story.append(KeepTogether(block))
        supporting = tuple(fact for fact in result.facts if fact not in section.kpis)
        if section.capability == "aggregator" and report.mode == "executive":
            keys = {"Settlement net sales", "Commission", "GST on commission", "Penalties", "Advertising", "TDS withheld",
                    "Pending expected payout", "Confirmed excess", "Fully reconciled settlements", "Missing bank credit settlements",
                    "Short payment settlements"}
            supporting = tuple(fact for fact in supporting if fact.label in keys)
        if supporting and (report.mode != "executive" or section.capability in {"aggregator", "bank", "ageing", "payables", "tender_variance"}):
            story.append(table(("Supporting measure", "Value"),
                               ((metric_label(fact.label, section), _number(fact, result.currency)) for fact in supporting),
                               (_WIDTH * .68, _WIDTH * .32), (1,)))
        if section.methodology:
            story.append(KeepTogether([p("Calculation methodology", subhead), p(section.methodology, notes)]))
        story.extend(evidence_blocks(section))
        groups = defaultdict(list)
        for row in result.rows:
            if not row.facts and section.capability not in {"source", "verify"}:
                continue
            if section.capability == "bank" and (row.document_role == "highlight" or
               row.document_role == "transaction" and report.mode != "audit" or
               row.document_role == "category" and report.mode == "executive"):
                continue
            if section.capability == "aggregator" and report.mode == "executive" and row.document_role == "transaction":
                continue
            if section.capability in {"outlets", "payables"} and report.mode == "executive" and not section.preserve_rows and len(result.rows) > 8:
                if len(groups.get((row.document_role, (), tuple(fact.label for fact in row.facts)), [])) >= 8:
                    continue
            groups[(row.document_role, tuple(name for name, _ in row.attributes), tuple(fact.label for fact in row.facts))].append(row)
        if groups:
            story.extend((CondPageBreak(64), p("Detailed financial records", table_title)))
        if section.capability == "sales" and section.comparison and report.mode != "executive" and result.start and result.end:
            period_rows = [(metric_label(fact.label, section), _number(fact, result.currency)) for fact in section.kpis
                           if fact.label.startswith(("Current ", "Baseline "))]
            if period_rows:
                story.append(table(("Period measure", "Amount"), period_rows, (_WIDTH * .68, _WIDTH * .32), (1,)))
        if section.capability == "bank":
            story.append(p("A dash marks the non-applicable side of a bank movement.", notes))
            if report.mode != "audit":
                story.append(p("Transaction-level records are available in the audit export.", notes))
        for (role, attrs, headers), rows in groups.items():
            if section.capability == "sales" and role and role != "transaction":
                story.extend((CondPageBreak(52), p(role, table_title)))
            if attrs:
                labels = ("Outlet / platform", *attrs, *headers, "Source")
                widths = tuple(_WIDTH * share for share in (.175, .15, .15, .13, .13, .12, .145))
                indices = tuple(range(1 + len(attrs), len(labels) - 1))
            elif len(headers) > 4:
                labels, widths, indices = ("Record", "Financial breakdown", "Workbook references"), (
                    _WIDTH * .23, _WIDTH * .55, _WIDTH * .22,
                ), ()
            else:
                labels = ("Record", *headers, "Workbook references")
                middle = _WIDTH * .54 / max(1, len(headers))
                first = _WIDTH - (middle * len(headers) + _WIDTH * .20)
                widths = (first, *(middle for _ in headers), _WIDTH * .20)
                indices = tuple(range(1, len(labels) - 1))
            content = []
            for row in rows:
                name = row.label if attrs else " - ".join(filter(None, (row.label, row.detail)))
                values = tuple("–" if fact.label in row.not_applicable and fact.value is None else _number(fact, result.currency)
                               for fact in row.facts)
                if len(headers) > 4 and not attrs:
                    values = (" / ".join(f"{key} {value}" for key, value in zip(headers, values, strict=True)),)
                refs = " / ".join(f"{block.sheet}!{', '.join(block.tokens)}" for block in compress_evidence(row.evidence))
                content.append((name, *(value for _, value in row.attributes), *values, refs))
            story.append(table(labels, content, widths, indices))
        if any(fact.value is None for fact in result.facts) or any(
            fact.value is None and fact.label not in row.not_applicable for row in result.rows for fact in row.facts
        ):
            story.append(p("Unavailable indicates that the available records do not establish the value. "
                           "A displayed zero is a calculated amount.", notes))
    with BytesIO() as buffer:
        doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=_MARGIN - 6, rightMargin=_MARGIN - 6,
                                topMargin=53, bottomMargin=52, title=report.title, author="LedgerFlow")
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        return buffer.getvalue()
