"""Resolve bounded conversational references against validated checkpoints."""

from calendar import month_name, monthrange
import re
from typing import get_args

from ledgerflow.agents.intent import Plan, ProposedCall, fill_date_basis
from ledgerflow.agents.contracts import Period, ReportingContext
from ledgerflow.agents.memory import Checkpoint
from ledgerflow.agents.tools import PayableArgs, RankingMetric, SalesMetric


_MONTHS = {name.casefold(): index for index, name in enumerate(month_name) if name}
_MONTH = "(" + "|".join(_MONTHS) + r")(?:\s+(\d{4}))?"
_PERIOD = re.compile(r"(?:what about|how about|and|same (?:for|in)|actually|make that)[:,]?\s+(?:in\s+)?" + _MONTH
                     + r"(?:\s+(?:at|for)\s+(.+))?", re.IGNORECASE)
_RELATIVE = re.compile(r"(?:what about|how about|and|same (?:for|in)|actually|make that)\s+(?:in\s+)?"
                       r"(last month|latest complete month)", re.I)
_MEASURES = {metric.replace("_", " "): metric for metric in get_args(SalesMetric)}
_MEASURE = re.compile(r"(?:what about|how about|and|same for|use)\s+(" + "|".join(_MEASURES)
                      + r")(?:\s+instead)?", re.I)
_ENTITY = re.compile(r"(?:what about|how about|same (?:for|at)|switch to|use)\s+(?:the\s+)?"
                     r"(outlet|branch|vendor|supplier|platform|channel)\s+(.+?)(?:\s+instead)?", re.I)
_COMPARE = re.compile(r"(?:now )?compare (?:that|it|this) (?:with|to|against) " + _MONTH, re.IGNORECASE)
_MULTI_PERIOD = re.compile(r"(?:repeat|redo|update|rerun|show) (?:both|all)(?: (?:sections|reports|analyses|operations))?"
                           r" (?:for|in) " + _MONTH, re.I)
_COMPARE_PAIR = re.compile(r"(?:now )?(?:please )?compare (?:(?:those|the|these) two|both) (?:months|periods)", re.IGNORECASE)
_PLATFORM = re.compile(r"(?:now )?compare (?:that|it|this) (?:with|to|against) (zomato|swiggy)", re.IGNORECASE)
_RANK = re.compile(r"(?:show(?: me)? |who is |which is )?(?:the )?"
                   r"(second|third|fourth|fifth|\d+(?:st|nd|rd|th))[- ]best (?:outlet|branch|restaurant)",
                   re.IGNORECASE)
_OVERDUE = re.compile(r"(?:how much|what portion) of (?:that|it|this) is (?:already )?overdue", re.IGNORECASE)
_PAY = re.compile(r"what (?:if|happens if) we pay (?:those|these) (?:vendors|suppliers)(?: now)?", re.IGNORECASE)
_EVIDENCE = re.compile(r"(?:show(?: me)?|give(?: me)?|cite) (?:the )?(?:supporting )?(?:evidence|sources)"
                       r"(?: for (?:that|it|this|the (?:last|previous) answer))?", re.IGNORECASE)
_REFERENCE = re.compile(r"\b(?:of that|those vendors|those suppliers|same as (?:before|above)|"
                        r"previous answer|compare (?:it|that|this)|for that period)\b", re.IGNORECASE)
_DATE_TOOLS = {"sales", "outlets", "aggregator", "payables", "ageing", "bank", "tender_variance"}
_PAYABLE_FIELDS = set(PayableArgs.model_fields) - {"limit", "offset"}


def _clarify(reason: str = "reference") -> Plan:
    return Plan(intent="clarify", reason=reason)


def fill_clarification(topic: str, reason: str, reply: str) -> str | None:
    value = reply.strip().rstrip(".!?")
    if reason == "date_basis":
        return fill_date_basis(topic, value)
    if reason == "dates" and not re.search(r"\b(?:" + "|".join(_MONTHS) + r"|\d{4}-\d{2}-\d{2})\b", topic, re.I):
        if re.fullmatch(r"(?:in\s+|for\s+)?(?:" + _MONTH + r"|\d{4}-\d{2}-\d{2})", value, re.I):
            return f"{topic.rstrip(' ?!.')} for {re.sub(r'^(?:in|for) ', '', value, flags=re.I)}"
    if reason == "platform" and not re.search(r"\b(?:zomato|swiggy)\b", topic, re.I):
        if re.fullmatch(r"zomato|swiggy|both(?: platforms)?", value, re.I):
            return f"{topic.rstrip(' ?!.')} for {value}"
    return None


def _period(match: re.Match) -> dict:
    month, year = match.group(1, 2)
    return {"kind": "month", "month": _MONTHS[month.casefold()], **({"year": int(year)} if year else {})}


def _replace(call: ProposedCall, overrides: dict, *, omit: tuple[str, ...] = ()) -> ProposedCall:
    return ProposedCall(tool=call.tool, arguments={
        **{key: value for key, value in call.arguments.items() if key not in omit}, **overrides,
    })


def compares_recent_periods(question: str) -> bool:
    return bool(_COMPARE_PAIR.fullmatch(question.strip().rstrip("?!.").strip()))


def _compare_recent(latest: Checkpoint | None, earlier: Checkpoint | None,
                    context: ReportingContext | None) -> Plan:
    if not latest or not earlier or not context or len(latest.calls) != 1 or len(earlier.calls) != 1:
        return _clarify()
    left, right = latest.calls[0], earlier.calls[0]
    if left.tool != right.tool or left.tool not in {"outlets", "sales"}:
        return _clarify()
    omitted = ("period", "offset", "limit", "leaders_only", "rank", "order")
    if any(call.arguments.get("baseline") or not call.arguments.get("period") or call.arguments.get("rank")
           or call.arguments.get("group", "total") != "total" for call in (left, right)):
        return _clarify()
    if _replace(left, {}, omit=omitted).arguments != _replace(right, {}, omit=omitted).arguments:
        return _clarify()
    if left.tool == "outlets" and left.arguments.get("metric", "net_sales") != "net_sales":
        return _clarify("metric")
    periods = [Period.model_validate(item.arguments["period"]).resolve(context)[0] for item in (left, right)]
    if periods[0] == periods[1] or any(
        (item.start.year, item.start.month, item.start.day) != (item.end.year, item.end.month, 1)
        or item.end.day != monthrange(item.end.year, item.end.month)[1] for item in periods
    ):
        return _clarify("dates")
    current, baseline = sorted(periods, key=lambda item: item.start, reverse=True)
    def dates(item) -> dict:
        return {"kind": "dates", "start": item.start.isoformat(), "end": item.end.isoformat()}
    return Plan(intent="financial", calls=(_replace(
        left, {"period": dates(current), "baseline": dates(baseline)}, omit=(*omitted, "group"),
    ),))


def resolve_follow_up(question: str, previous: Checkpoint | None, *, earlier: Checkpoint | None = None,
                      context: ReportingContext | None = None) -> Plan | None:
    text = question.strip().rstrip("?!.").strip()
    calls = previous.calls if previous else ()
    if compares_recent_periods(question):
        return _compare_recent(previous, earlier, context)
    if _EVIDENCE.fullmatch(text):
        return Plan(intent="financial", calls=calls, include_evidence=True) if calls else _clarify("source")
    if scope := _MULTI_PERIOD.fullmatch(text):
        if not calls or any(call.tool not in _DATE_TOOLS or call.arguments.get("baseline") for call in calls):
            return _clarify("dates")
        return Plan(intent="financial", calls=tuple(_replace(call, {"period": _period(scope)}, omit=("offset",))
                                                    for call in calls))
    period, relative, measure, entity, comparison, platform, rank, overdue, pay = (
        pattern.fullmatch(text) for pattern in (_PERIOD, _RELATIVE, _MEASURE, _ENTITY, _COMPARE, _PLATFORM, _RANK, _OVERDUE, _PAY)
    )
    if not any((period, relative, measure, entity, comparison, platform, rank, overdue, pay)):
        return _clarify() if _REFERENCE.search(text) else None
    if len(calls) != 1:
        return _clarify()
    previous_call, = calls
    name = previous_call.tool
    arguments = previous_call.arguments
    if relative and name in _DATE_TOOLS:
        kind = relative[1].casefold().replace(" ", "_")
        return Plan(intent="financial", calls=(_replace(previous_call, {"period": {"kind": kind}}, omit=("baseline", "offset")),))
    if measure:
        metric = _MEASURES[measure[1].casefold()]
        if name == "sales" or (name == "outlets" and metric in get_args(RankingMetric) and not arguments.get("baseline")):
            return Plan(intent="financial", calls=(_replace(previous_call, {"metric": metric}, omit=("metrics", "offset")),))
        return _clarify("metric")
    if entity:
        dimension = {"outlet": "outlets", "branch": "outlets", "vendor": "vendors", "supplier": "vendors",
                     "platform": "platforms", "channel": "channels"}[entity[1].casefold()]
        supported = {"sales": {"outlets", "channels"}, "outlets": {"outlets", "channels"},
                     "aggregator": {"outlets", "platforms"}, "tender_variance": {"outlets"},
                     "payables": {"vendors"}, "ageing": {"vendors"}}
        if dimension in supported.get(name, ()):
            return Plan(intent="financial", calls=(_replace(previous_call, {dimension: [entity[2]]}, omit=("offset",)),))
        return _clarify("entities")
    if period and name in _DATE_TOOLS:
        overrides = {"period": _period(period)}
        if entity := period.group(3):
            if name == "aggregator" and entity.casefold() in {"zomato", "swiggy"}:
                overrides["platforms"] = [entity.casefold()]
            elif name in {"sales", "outlets", "aggregator", "tender_variance"}:
                overrides["outlets"] = [entity]
            elif name in {"payables", "ageing"}:
                overrides["vendors"] = [entity]
            else:
                return _clarify("entities")
        return Plan(intent="financial", calls=(_replace(previous_call, overrides, omit=("baseline", "offset")),))
    if comparison and arguments.get("period") and name in {"sales", "outlets"}:
        if name == "outlets" and arguments.get("metric", "net_sales") != "net_sales":
            return _clarify("metric")
        overrides = {"baseline": _period(comparison)}
        discard = ("baseline", "leaders_only", "rank", "offset") if name == "outlets" else ("baseline", "group", "offset")
        return Plan(intent="financial", calls=(_replace(previous_call, overrides, omit=discard),))
    if platform and name in {"aggregator", "sales"}:
        field = "platforms" if name == "aggregator" else "channels"
        current = arguments.get(field, [])
        requested = platform.group(1).casefold()
        if len(current) == 1 and current[0].casefold() in {"zomato", "swiggy"} and current[0].casefold() != requested:
            return Plan(intent="financial", calls=(previous_call, _replace(previous_call, {field: [requested]})))
    if rank and name == "outlets" and not arguments.get("baseline"):
        ordinal = rank.group(1).casefold()
        position = {"second": 2, "third": 3, "fourth": 4, "fifth": 5}.get(ordinal)
        position = position if position is not None else int(ordinal[:-2])
        return Plan(intent="financial", calls=(_replace(
            previous_call, {"rank": position, "order": "highest"}, omit=("leaders_only", "offset"),
        ),))
    if (overdue or pay) and name == "payables":
        if previous.partial_selection:
            return _clarify("entities")
        scope = {key: value for key, value in arguments.items() if key in _PAYABLE_FIELDS}
        if overdue:
            return Plan(intent="financial", calls=(ProposedCall(tool="ageing", arguments=scope),))
        return Plan(intent="financial", calls=(ProposedCall(
            tool="cash_flow", arguments={"scenario": "pay_payables", "payables_scope": scope},
        ),))
    return _clarify()
