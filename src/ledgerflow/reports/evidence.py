"""Lossless compression of verified worksheet coordinates."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from ledgerflow.agents.contracts import Citation


@dataclass(frozen=True)
class SheetEvidence:
    sheet: str
    ranges: tuple[tuple[int, int], ...]

    @property
    def count(self) -> int:
        return sum(last - first + 1 for first, last in self.ranges)

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(str(first) if first == last else f"{first}-{last}" for first, last in self.ranges)


def compress_evidence(refs: Iterable[Citation]) -> tuple[SheetEvidence, ...]:
    sheets = defaultdict(set)
    for ref in refs:
        sheets[ref.worksheet].add(ref.row)
    output = []
    for name, rows in sorted(sheets.items()):
        ranges = []
        for row in sorted(rows):
            if ranges and ranges[-1][1] + 1 == row:
                ranges[-1] = (ranges[-1][0], row)
            else:
                ranges.append((row, row))
        output.append(SheetEvidence(name, tuple(ranges)))
    return tuple(output)


def expand_evidence(sheets: Iterable[SheetEvidence]) -> set[Citation]:
    return {Citation(worksheet=sheet.sheet, row=row) for sheet in sheets
            for start, end in sheet.ranges for row in range(start, end + 1)}
