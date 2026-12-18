"""Normalize chat presentation before interpreting financial meaning."""

from dataclasses import dataclass
import re
from typing import Literal
from unicodedata import category, normalize


_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"', "？": "?", "！": "!",
})
_DATE = r"[0-9]{1,4}[-/.][0-9]{1,2}[-/.][0-9]{1,4}"
_TIME = r"[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?:\s*[ap]m)?"
_CLIPBOARD = re.compile(
    rf"^(?:\[(?:{_DATE},?\s+{_TIME}|{_TIME},?\s+{_DATE})\]\s*|{_DATE},?\s+{_TIME}\s+[-–]\s+)"
    r"[^:\n]{1,64}:\s*",
    re.IGNORECASE,
)
_QUESTION_LABEL = re.compile(r"^(?:question|q):\s*", re.IGNORECASE)
_MARKER = re.compile(r"^(?:[0-9]{1,3}[.)]|\([0-9]{1,3}\)|[-*•●◦▪‣]|>+)\s+(?=[^\W\d_]|[>\"'(])")
_QUOTED_LIST = re.compile(r"^>+\s+(?=(?:[0-9]{1,3}[.)]|\([0-9]{1,3}\))\s+[^\W\d_])")
_DOTTED_DAY = re.compile(
    r"^(?:[1-9]|[12][0-9]|3[01])\.\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b",
    re.IGNORECASE,
)
_TERMINAL_MARKS = re.compile(r"([?!])(?:\s*[?!])+\s*$")
_POLITE = r"(?:please\s+)?(?:(?:can|could|would) you\s+)?"
_REFERENCE = r"(?:\s+(?:for|behind|from|of|about)\s+(?:that|this|it|(?:the|your|my) (?:last |previous )?(?:answer|report|result)))?"
_DETAILS = re.compile(
    rf"{_POLITE}(?:(?:show|give|provide|send)(?: me)?\s+)?(?:the\s+)?"
    rf"(?:more details|(?:full |detailed )?(?:breakdown|details|explanation)){_REFERENCE}|"
    rf"{_POLITE}(?:explain|break down|expand on)\s+(?:that|this|it|(?:the|your) (?:answer|report|result|calculation))|"
    rf"{_POLITE}(?:explain how you calculated (?:it|that|this)|how did you (?:calculate|get|work out) (?:it|that|this)"
    r"|how was (?:it|that|this) calculated)",
    re.IGNORECASE,
)
_EVIDENCE = re.compile(
    rf"{_POLITE}(?:(?:show|give|provide|cite|list)(?: me)?\s+)?(?:the\s+)?"
    rf"(?:(?:supporting |source )?evidence|(?:workbook |source )?(?:references|sources|citations)|proof){_REFERENCE}|"
    r"where did (?:that|this|the) (?:figure|number|amount|result) come from",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChatInput:
    question: str
    issue: Literal["multiple_messages", "empty", "ambiguous_correction"] | None = None


def normalize_question(text: str) -> ChatInput:
    """Remove unambiguous chat wrappers while preserving dates, currency and identifiers."""
    text = normalize("NFC", text).translate(_PUNCTUATION)
    text = "".join(ch for ch in text if category(ch) != "Cf" or ch in {"\u200c", "\u200d"})
    lines = []
    envelopes = 0
    for original in text.splitlines():
        line = " ".join(original.split())
        line, copies = _CLIPBOARD.subn("", line, count=1)
        envelopes += copies
        line = _QUOTED_LIST.sub("", line, count=1)
        while line and not _DOTTED_DAY.match(line):
            next_line = _MARKER.sub("", line, count=1)
            if next_line == line:
                break
            line = next_line
        line = _QUESTION_LABEL.sub("", line, count=1)
        if line:
            lines.append(line)
    if envelopes > 1:
        return ChatInput("", "multiple_messages")
    question = " ".join(lines)
    for wrapper in ('"', "**", "`"):
        width = len(wrapper)
        if len(question) > 2 * width and question.startswith(wrapper) and question.endswith(wrapper):
            question = question[width:-width].strip()
    question = _TERMINAL_MARKS.sub(r"\1", question)
    if not any(ch.isalnum() for ch in question):
        return ChatInput("", "empty")
    return ChatInput(question)


def normalize_voice(text: str) -> ChatInput:
    parsed = normalize_question(text)
    if parsed.issue:
        return parsed
    question = re.sub(r"^(?:(?:um|uh|erm)[ ,.-]+)+", "", parsed.question, flags=re.I)
    correction = re.split(r"[,.]\s*(?:sorry[, ]+)?(?:i mean|let me restate that)[,: ]+", question, maxsplit=1, flags=re.I)
    if len(correction) == 2:
        restated = correction[1].strip()
        # An explicitly restated question can replace the earlier utterance. A dangling amount or name cannot.
        if re.match(r"(?:please\s+)?(?:show|which|how|what|compare|generate|calculate|create|give|list)\b", restated, re.I):
            return ChatInput(restated)
        return ChatInput("", "ambiguous_correction")
    return ChatInput(question)


def report_request(question: str) -> Literal["details", "evidence"] | None:
    """Recognize only requests about the report already shown in this chat."""
    text = re.sub(r"(?:,\s*|\s+)please$", "", question.rstrip(" ?!."), flags=re.IGNORECASE)
    if _DETAILS.fullmatch(text):
        return "details"
    if _EVIDENCE.fullmatch(text):
        return "evidence"
    return None
