"""Reusable, read-only checks for tabular financial sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any, Iterable
from unicodedata import normalize

from ledgerflow.ingestion.explore import Row, Section, read_workbook


CENT = Decimal("0.01")
ZERO = Decimal(0)


@dataclass(frozen=True)
class Finding:
    code: str
    classification: str
    severity: str
    worksheet: str
    columns: tuple[str, ...]
    affected_rows: int
    example_rows: tuple[int, ...]
    source_rows: tuple[int, ...]


@dataclass
class Audit:
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def flag(
        self,
        code: str,
        worksheet: str,
        columns: Iterable[str],
        rows: Iterable[int],
        classification: str = "potential_anomaly",
        severity: str = "medium",
    ) -> None:
        unique = sorted(set(rows))
        if unique:
            self.findings.append(Finding(
                code, classification, severity, worksheet, tuple(columns), len(unique), tuple(unique[:5]), tuple(unique),
            ))

    def result(self) -> dict[str, Any]:
        return {"findings": [asdict(item) for item in self.findings], "metrics": self.metrics}


def missing(value: Any) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def decimal_number(value: Any, *, allow_text: bool = False) -> Decimal | None:
    """Read a finite numeric cell exactly enough to preserve source decimal digits."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        return None
    if isinstance(value, str) and (not allow_text or not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value.strip())):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def check_date(value: Any) -> tuple[str, date | None]:
    """Classify Excel dates, supported text dates, and unresolved numeric date orders."""
    if isinstance(value, datetime):
        return "excel_date", value.date()
    if isinstance(value, date):
        return "excel_date", value
    if missing(value):
        return "missing", None
    if not isinstance(value, str):
        return "invalid", None
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y"):
        try:
            return "text_date", datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    candidates = numeric_date_candidates(text)
    if len(candidates) > 1:
        return "ambiguous", None
    if candidates:
        return "text_date", next(iter(candidates))
    return "invalid", None


def numeric_date_candidates(text: str) -> frozenset[date]:
    """Return both calendar interpretations without selecting a date order."""
    numeric = re.fullmatch(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{2}|\d{4})", text.strip())
    if numeric is None:
        return frozenset()
    year = "%y" if len(numeric.group(4)) == 2 else "%Y"
    separator = numeric.group(2)
    candidates = set()
    for left, right in (("%d", "%m"), ("%m", "%d")):
        try:
            candidates.add(datetime.strptime(text.strip(), separator.join((left, right, year))).date())
        except ValueError:
            continue
    return frozenset(candidates)


def identifier(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return normalize("NFKC", value).strip().casefold()


def name_key(value: Any) -> str | None:
    key = identifier(value)
    if key is None:
        return None
    return " ".join("".join(char if char.isalnum() else " " for char in key).split()) or None


def value(section: Section, row: Row, heading: str) -> Any:
    return section.field(row, heading).effective_value


def name_index(section: Section, label: str, key: str) -> dict[str, set[str]]:
    index = defaultdict(set)
    for row in section.records:
        name = name_key(value(section, row, label))
        token = identifier(value(section, row, key))
        if name and token:
            index[name].add(token)
    return dict(index)


def resolve_name(raw: Any, index: dict[str, set[str]]) -> tuple[str, str | None]:
    key = name_key(raw)
    if key is None:
        return ("missing" if missing(raw) else "unmatched"), None
    matches = index.get(key, set())
    if len(matches) == 1:
        return "matched", next(iter(matches))
    return ("ambiguous" if matches else "unmatched"), None


def audit_identifiers(audit: Audit, worksheet: str, section: Section) -> None:
    for fields in section.spec.keys:
        candidates = defaultdict(list)
        absent = []
        invalid = []
        for row in section.records:
            values = tuple(value(section, row, heading) for heading in fields)
            if any(missing(item) for item in values):
                absent.append(row.number)
                continue
            if any(isinstance(item, str) and identifier(item) is None for item in values):
                invalid.append(row.number)
                continue
            canonical = tuple(identifier(item) if isinstance(item, str) else item for item in values)
            candidates[canonical].append(row.number)
        repeated = [number for rows in candidates.values() if len(rows) > 1 for number in rows]
        audit.flag("incomplete_candidate_key", worksheet, fields, absent, "context_dependent", "low")
        audit.flag("invalid_candidate_key", worksheet, fields, invalid)
        audit.flag("repeated_candidate_key", worksheet, fields, repeated)


def audit_equation(
    audit: Audit,
    worksheet: str,
    section: Section,
    target: str,
    terms: tuple[tuple[str, int | Decimal], ...],
    *,
    product: tuple[str, str] | None = None,
    only: Iterable[Row] | None = None,
    tolerance: Decimal = CENT,
    classification: str = "confirmed_difference",
    severity: str = "high",
) -> None:
    headings = tuple(heading for heading, _ in terms) + (product or ())
    unequal, unavailable = [], []
    deviations = []
    eligible = section.records if only is None else only
    checked = 0
    for row in eligible:
        actual = decimal_number(value(section, row, target))
        inputs = {heading: decimal_number(value(section, row, heading)) for heading in headings}
        if actual is None or any(number is None for number in inputs.values()):
            unavailable.append(row.number)
            continue
        expected = sum((inputs[heading] * sign for heading, sign in terms), ZERO)
        if product:
            expected += inputs[product[0]] * inputs[product[1]]
        checked += 1
        deviation = abs(actual - expected)
        if deviation > tolerance:
            unequal.append(row.number)
            deviations.append(deviation)
    key = f"{worksheet}.{target}"
    audit.metrics.setdefault("equations_checked", {})[key] = checked
    if deviations:
        audit.metrics.setdefault("equation_absolute_deviation_range", {})[key] = [str(min(deviations)), str(max(deviations))]
    audit.flag("calculation_mismatch", worksheet, (target, *headings), unequal, classification, severity)
    audit.flag("calculation_inputs_unavailable", worksheet, (target, *headings), unavailable)


def audit_numeric(
    audit: Audit,
    worksheet: str,
    section: Section,
    heading: str,
    *,
    optional: bool = False,
    signed: bool = False,
    integer: bool = False,
    upper: Decimal | None = None,
) -> None:
    flags = defaultdict(list)
    formats = Counter()
    for row in section.records:
        cell = section.field(row, heading)
        raw = cell.effective_value
        if missing(raw):
            if not optional:
                flags["missing_required_number"].append(row.number)
            continue
        number = decimal_number(raw)
        formats[cell.number_format or "General"] += 1
        if number is None:
            code = "numeric_value_stored_as_text" if decimal_number(raw, allow_text=True) is not None else "invalid_number"
            flags[code].append(row.number)
            continue
        if (not signed and number < 0) or (upper is not None and number > upper):
            flags["unexpected_numeric_range"].append(row.number)
        if integer and number != number.to_integral_value():
            flags["noninteger_count"].append(row.number)
    audit.metrics.setdefault("number_formats", {})[f"{worksheet}.{heading}"] = dict(formats)
    for code, rows in flags.items():
        audit.flag(code, worksheet, (heading,), rows, "confirmed_format_error" if code != "unexpected_numeric_range" else "potential_anomaly")


def audit_date(audit: Audit, worksheet: str, section: Section, heading: str, *, optional: bool = False) -> None:
    states = defaultdict(list)
    for row in section.records:
        status, _ = check_date(value(section, row, heading))
        states[status].append(row.number)
    audit.metrics.setdefault("date_types", {})[f"{worksheet}.{heading}"] = {status: len(rows) for status, rows in states.items()}
    audit.flag("date_stored_as_text", worksheet, (heading,), states["text_date"], "confirmed_format_inconsistency", "low")
    audit.flag("ambiguous_date", worksheet, (heading,), states["ambiguous"], "potential_anomaly", "high")
    audit.flag("invalid_date", worksheet, (heading,), states["invalid"], "confirmed_format_error", "high")
    if not optional:
        audit.flag("missing_required_date", worksheet, (heading,), states["missing"], "confirmed_missing", "high")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a restaurant workbook without changing it.")
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    from ledgerflow.ingestion.restaurant_checks import audit_restaurant

    print(json.dumps(audit_restaurant(read_workbook(args.workbook)), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
