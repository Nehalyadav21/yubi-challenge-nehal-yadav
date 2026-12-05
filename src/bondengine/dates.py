"""Calendar arithmetic with no third-party dependencies.

All schedule dates are *unadjusted* (no business-day rolling): accrual and
discounting conventions in this engine are defined on the contractual dates.
"""
from __future__ import annotations

from datetime import date

_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and is_leap(year):
        return 29
    return _DAYS[month - 1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clipped to the target month length (31 Aug - 6M -> 28/29 Feb).
    With ``end_of_month`` set, a month-end input always maps to a month-end
    output (28 Feb + 6M -> 31 Aug), which is the standard bond EOM rule.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    dim = days_in_month(year, month)
    if end_of_month and is_month_end(d):
        return date(year, month, dim)
    return date(year, month, min(d.day, dim))


def parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())
