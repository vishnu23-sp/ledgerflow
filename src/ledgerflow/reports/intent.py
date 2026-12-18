"""Recognize document actions without changing the underlying financial intent."""

from dataclasses import dataclass
import re
from typing import Literal

ReportMode = Literal["executive", "detailed", "audit"]


def report_mode(question: str) -> ReportMode:
    if re.search(r"\baudit\b|\b(?:all|every|complete|full)\s+(?:[\d,]+\s+)?"
                 r"(?:(?:bank|payout|sales|posted)\s+)?(?:transactions?|movements?|source records)\b|"
                 r"\btransaction[- ]level\b", question, re.I):
        return "audit"
    if re.search(r"\b(?:detailed|breakdown|full report|supporting evidence)\b", question, re.I):
        return "detailed"
    return "executive"

@dataclass(frozen=True)
class ReportRequest:
    mode: Literal["new", "previous", "clarify"]
    question: str = ""
    presentation: ReportMode = "executive"
    allow_older: bool = False


_PREFIX = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would) you\s+)?"
    r"(?:(?:generate|create|prepare|build|make|write|export|download|send|give|get|produce)\b\s*"
    r"(?:me\s+)?(?:a\s+|the\s+|an\s+)?(?:detailed\s+|executive\s+|audit\s+|financial\s+|verified\s+)*"
    r"(?:pdf(?:\s+report)?|report)(?:\s+(?:of|on|for|about)\s+)?\s*)", re.I,
)
_SUFFIX = re.compile(
    r"\s+(?:(?:and\s+(?:then\s+)?(?:export|send|create|generate|give)\s+(?:(?:me|it)\s+)?(?:as\s+)?(?:an?\s+)?pdf(?:\s+(?:report|file))?)"
    r"|(?:as|in)\s+(?:an?\s+)?pdf(?:\s+(?:report|file|format))?|pdf(?:\s+(?:report|file))?|report)\s*$", re.I,
)
_BACK_REFERENCE = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would) you\s+)?(?:(?:export|send|download|save|give)\s+(?:me\s+)?)?"
    r"(?:(?:this|that|the (?:previous|last(?: successful)?|latest|current)|my (?:previous|last(?: successful)?|latest))\s+(?:answer|result|report|analysis)|it)"
    r"(?:\s+(?:as|in)\s+(?:a\s+)?pdf(?:\s+report)?)?$", re.I,
)
_EVIDENCE_ONLY = re.compile(
    r"^(?:with\s+(?:the\s+)?(?:supporting\s+)?(?:evidence|source evidence|sources|citations))?$", re.I,
)
_ACTION = re.compile(r"^(?:please\s+)?(?:(?:can|could|would) you\s+)?"
                     r"(?:create|generate|prepare|build|make|export|send|give|produce)\s+(?:me\s+)?"
                     r"(?:a\s+|an\s+|the\s+)?", re.I)
_DOCUMENT_ACTION_SUFFIX = re.compile(
    r"(?P<clause>(?:[,;]\s*(?:and\s+)?|\.\s*|\s+\band\b\s+)"
    r"(?:(?:please|then)\s+)*(?:generate|create|prepare|build|make|write|export|download|send|give|produce|attach)\b"
    r"[^.!?]{0,100}?\bpdf\b[^.!?]*[.!?]*$)",
    re.I,
)
_SPOKEN_PDF = re.compile(r"\bp[.\s]+d[.\s]+f\b\.?", re.I)
_ADDRESS = re.compile(r"^(?:(?:hi|hello|hey|ok(?:ay)?|ledgerflow)\s*[,!]+\s*|(?:hey|hi|hello|okay)\s+ledgerflow\b[ ,]*)+", re.I)
_POLITE_REQUEST = re.compile(r"^(?:(?:can|could|would) you\s+)?please[ ,]+", re.I)
_DIRECT_REQUEST = re.compile(r"^i(?:['’]d| would) (?:like|want) (?:you to )?|^i (?:want|need) ", re.I)
_REPORT_NOUN = re.compile(r"^(?:an?\s+|the\s+)?(?:detailed\s+|financial\s+|verified\s+)?(?:pdf\b|report\b)", re.I)
_DOCUMENT_INSTRUCTION = re.compile(r"\b(?:as|in)\s+(?:an?\s+|the\s+)?pdf\b|"
                                   r"\b(?:attach|send|export|save|download|deliver|give)\b[^.!?]{0,50}\bpdf\b", re.I)
_NO_DOCUMENT = re.compile(r"\b(?:no|without|skip|(?:do not|don['’]t) (?:send|make|create|generate|export|attach))"
                          r"\s+(?:an?\s+|the\s+)?pdf\b", re.I)


def parse_report_request(question: str) -> ReportRequest | None:
    text = _SPOKEN_PDF.sub("PDF", question.strip()).rstrip(".!? ")
    text = _POLITE_REQUEST.sub("", _ADDRESS.sub("", text))
    if desire := _DIRECT_REQUEST.match(text):
        remainder = text[desire.end():]
        if _REPORT_NOUN.match(remainder):
            text = f"Create {remainder}"
        elif _ACTION.match(remainder):
            text = remainder
    presentation = report_mode(text)
    if not text or _NO_DOCUMENT.search(text):
        return None
    if _BACK_REFERENCE.fullmatch(text) and re.search(r"\bpdf\b|\b(?:export|download|save)\b", text, re.I):
        return ReportRequest("previous", presentation=presentation,
                             allow_older=bool(re.search(r"\b(?:previous|last successful)\b", text, re.I)))
    document_suffix = False
    if suffix := _DOCUMENT_ACTION_SUFFIX.search(text):
        remainder = text[:suffix.start("clause")].strip(" ,;:")
        if remainder:
            text = remainder
            document_suffix = True
    stripped = _PREFIX.sub("", text, count=1)
    if stripped != text:
        if _EVIDENCE_ONLY.fullmatch(stripped) and stripped:
            return ReportRequest("previous", presentation=presentation)
        return ReportRequest("new", stripped, presentation) if stripped else ReportRequest("clarify")
    if document_suffix:
        return ReportRequest("new", text, presentation)
    stripped = _SUFFIX.sub("", text, count=1)
    if stripped != text and (re.search(r"\bpdf\b", text, re.I) or _ACTION.match(text)):
        return ReportRequest("new", _ACTION.sub("", stripped, count=1), presentation)
    if presentation == "audit" and re.match(r"^(?:please\s+)?(?:export|download)\b", text, re.I):
        return ReportRequest("new", _ACTION.sub("", text, count=1), presentation)
    if _ACTION.match(text) and re.search(r"\b(?:pdf|report)\b", text, re.I):
        return ReportRequest("new", text, presentation)
    if _DOCUMENT_INSTRUCTION.search(text):
        return ReportRequest("new", text, presentation)
    return None
