"""Resolve the supported references between verified financial operations."""

from dataclasses import replace
from itertools import zip_longest

from ledgerflow.agents.contracts import ToolResult
from ledgerflow.agents.intent import ValidatedCall
from ledgerflow.agents.tools import PayableArgs, ToolRegistry


def resolve_operation(registry: ToolRegistry, operation: ValidatedCall,
                      previous: dict[str, tuple[ValidatedCall, ToolResult]]) -> ValidatedCall:
    if operation.arguments is not None:
        return operation
    supplied = dict(operation.static_arguments or {})
    if not operation.references and operation.tool == "source":
        # Older plans request evidence by depending on one or more verified results.
        addresses = {}
        columns = zip_longest(*(previous[key][1].evidence for key in operation.depends_on))
        for column in columns:
            addresses.update(dict.fromkeys(ref for ref in column if ref is not None))
            if len(addresses) >= 12:
                break
        supplied["references"] = tuple(addresses)[:12]
    for field, reference in operation.references:
        origin, result = previous[reference.operation]
        if reference.select == "evidence":
            value = result.evidence[:12]
        elif reference.select == "period":
            if result.start is None or result.end is None:
                raise ValueError("The prerequisite has no dated result.")
            value = {"kind": "dates", "start": result.start, "end": result.end}
        elif reference.select == "payables_scope":
            if origin.tool != "payables" or getattr(origin.arguments, "view", None) != "summary" or not result.record_count:
                raise ValueError("Use a verified payable summary as the payment scope.")
            value = origin.arguments.model_dump(include=set(PayableArgs.model_fields) - {"limit", "offset"},
                                               exclude_defaults=True, exclude_none=True)
        else:
            vendor = reference.select == "first_vendor"
            compatible = (origin.tool == "payables" and getattr(origin.arguments, "view", None) == "outstanding_vendors"
                          or origin.tool == "ageing" and getattr(origin.arguments, "view", None) == "vendors") if vendor else (
                origin.tool == "outlets" and not getattr(origin.arguments, "baseline", None)
            )
            ranked = tuple(row for row in result.rows if row.facts and row.facts[0].value is not None
                           and (vendor or (row.detail or "").startswith("Rank ")))
            if not compatible or not ranked or (
                len(ranked) > 1 and ranked[0].facts[0].value == ranked[1].facts[0].value
            ):
                raise ValueError("The prerequisite did not identify one ranked entity.")
            value = (ranked[0].label,)
        supplied[field] = value
    return replace(operation, arguments=registry.prepare(operation.tool, supplied))
