"""Shared snapshot selection, periods, arithmetic, and provenance."""

from __future__ import annotations

from calendar import monthrange
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import Generic, TypeVar
from uuid import UUID

import duckdb

from ledgerflow.db import open_database
from ledgerflow.ingestion.quality import identifier, name_key


ZERO = Decimal(0)
T = TypeVar("T")


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date

    def __post_init__(self) -> None:
        if any(not isinstance(day, date) or isinstance(day, datetime) for day in (self.start, self.end)):
            raise ValueError("Supply calendar dates for both range endpoints.")
        if self.end < self.start:
            raise ValueError("The range end precedes the start.")

    def contains(self, day: date | None) -> bool:
        return day is not None and self.start <= day <= self.end


def month_period(year: int, month: int) -> DateRange:
    return DateRange(date(year, month, 1), date(year, month, monthrange(year, month)[1]))


def comparable_months(year: int, month: int, end: date) -> tuple[DateRange, DateRange]:
    current = month_period(year, month)
    previous_month = current.start - timedelta(days=1)
    previous = month_period(previous_month.year, previous_month.month)
    if current.contains(end) and end < current.end:
        return (DateRange(current.start, end),
                DateRange(previous.start, previous.start.replace(day=min(end.day, previous.end.day))))
    return current, previous


@dataclass(frozen=True, order=True)
class SourceRef:
    worksheet: str
    row: int


def evidence(refs: Iterable[SourceRef]) -> tuple[SourceRef, ...]:
    return tuple(sorted(set(refs)))


@dataclass(frozen=True)
class Report(Generic[T]):
    metric: str
    value: T
    currency: str
    period: DateRange | None
    reporting_date: date
    workbook_id: UUID
    filters: tuple[tuple[str, tuple[str, ...]], ...]
    record_count: int
    methodology: str
    data_sources: tuple[str, ...]
    source_evidence: tuple[SourceRef, ...]
    verification: str
    warnings: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()


def complete_sum(values: Iterable[Decimal | None]) -> Decimal | None:
    """Sum a complete nonempty set. An unknown input invalidates the total."""
    items = tuple(values)
    return None if not items or None in items else money_sum(items)


def money_sum(values: Iterable[Decimal]) -> Decimal:
    """Use DuckDB's maximum DECIMAL precision regardless of the caller's context."""
    with localcontext(Context(prec=38)):
        return sum(values, ZERO)


def money_difference(left: Decimal, right: Decimal) -> Decimal:
    return money_sum((left, right.copy_negate()))


def rounded_money_product(amount: Decimal, rate: Decimal) -> Decimal:
    with localcontext(Context(prec=38)):
        return (amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def ratio(numerator: Decimal | None, denominator: Decimal | int | None, *, percent: bool = False) -> Decimal | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    with localcontext(Context(prec=50)):
        return (numerator * (100 if percent else 1) / denominator).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def growth(current: Decimal | None, baseline: Decimal | None) -> Decimal | None:
    return None if current is None or baseline is None else ratio(money_difference(current, baseline), baseline, percent=True)


@dataclass(frozen=True)
class Dimension:
    id: UUID | None
    code: str | None
    label: str
    kind: str


class FinanceData:
    def __init__(self, connection: duckdb.DuckDBPyConnection, workbook_id: UUID | None = None):
        self.connection = connection
        scope = "" if workbook_id is None else "WHERE workbook_id = ?"
        rows = connection.execute(f"""
            SELECT workbook_id, currency_code, reporting_date FROM ledgerflow.raw_workbook {scope}
        """, [] if workbook_id is None else [workbook_id]).fetchall()
        if len(rows) != 1:
            raise ValueError("Select one imported workbook snapshot by its ID.")
        self.workbook_id, self.currency, self.reporting_date = rows[0]
        if self.reporting_date is None:
            raise ValueError("The workbook snapshot has no reporting date.")

    def query(self, sql: str, parameters: Iterable[object] = ()) -> list[tuple]:
        """Bind the workbook ID first, followed by the operation's filters."""
        return self.connection.execute(sql, [self.workbook_id, *parameters]).fetchall()

    def dimensions(self, kind: str) -> dict[UUID, Dimension]:
        if kind == "outlet":
            query = "SELECT location_id, outlet_code, location_name, location_type FROM ledgerflow.dim_location WHERE workbook_id = ?"
        elif kind == "vendor":
            query = "SELECT vendor_id, vendor_code, vendor_name, coalesce(category, 'Unclassified') FROM ledgerflow.dim_vendor WHERE workbook_id = ?"
        else:
            raise ValueError(f"Unknown dimension: {kind}.")
        return {row[0]: Dimension(*row) for row in self.query(query)}

    def resolve(self, kind: str, names: tuple[str, ...]) -> tuple[UUID, ...]:
        if not names:
            return ()
        entries = self.dimensions(kind)
        aliases = self.query("SELECT alias_key, location_id FROM ledgerflow.dim_location_alias WHERE workbook_id = ?") if kind == "outlet" else []
        resolved = []
        for name in names:
            token = identifier(name)
            key = name_key(name)
            candidates = {entry.id for entry in entries.values() if token == str(entry.id)
                          or (token is not None and token == identifier(entry.code))
                          or (key is not None and key == name_key(entry.label))}
            candidates.update(location for alias, location in aliases if key and alias == key)
            if len(candidates) != 1:
                raise ValueError(f"{kind.capitalize()} {name!r} is unknown or ambiguous.")
            resolved.append(next(iter(candidates)))
        return tuple(dict.fromkeys(resolved))

    def report(self, metric: str, value: T, period: DateRange | None, filters: tuple,
               count: int, method: str, sources: tuple[str, ...], refs: Iterable[SourceRef],
               *, warnings: Iterable[str] = (), assumptions: tuple[str, ...] = (),
               verification: str | None = None) -> Report[T]:
        quality = tuple(dict.fromkeys(warnings))
        return Report(metric, value, self.currency, period, self.reporting_date, self.workbook_id, filters,
                      count, method, sources, evidence(refs), verification or
                      ("no_records" if not count else "review_required" if quality else "source_backed"), quality, assumptions)


@contextmanager
def open_finance(path: Path, workbook_id: UUID | None = None) -> Iterator[FinanceData]:
    with open_database(path, read_only=True) as connection:
        yield FinanceData(connection, workbook_id)


def select_labels(requested: tuple[str, ...], available: Iterable[str], kind: str) -> tuple[str, ...]:
    labels: dict[str, set[str]] = {}
    for label in available:
        key = identifier(label)
        if key:
            labels.setdefault(key, set()).add(label.strip().lower())
    result = []
    for item in requested:
        key = identifier(item)
        if key not in labels:
            raise ValueError(f"Unknown {kind}: {item!r}.")
        result.extend(sorted(labels[key]))
    return tuple(dict.fromkeys(result))
