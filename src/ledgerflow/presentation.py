"""Exact financial number formatting shared by chat and documents."""

from decimal import Decimal


def _group_indian(digits: str) -> str:
    if len(digits) <= 3:
        return digits
    rest, tail = digits[:-3], digits[-3:]
    groups = [rest[max(0, end - 2):end] for end in range(len(rest), 0, -2)]
    return ",".join((*reversed(groups), tail))


def indian_value(value: Decimal | int | None, unit: str, currency: str | None) -> str:
    if value is None:
        return "unavailable"
    sign = "−" if value < 0 else ""
    whole, _, fraction = format(value, "f").lstrip("-").partition(".")
    if unit == "count":
        return sign + _group_indian(whole)
    fraction = fraction.rstrip("0").ljust(2, "0")
    if unit == "percent":
        return f"{sign}{whole}.{fraction}%"
    prefix = "₹" if currency == "INR" else f"{currency} " if currency else ""
    return f"{sign}{prefix}{_group_indian(whole)}.{fraction}"
