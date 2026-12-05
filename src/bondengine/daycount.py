"""Day-count conventions.

Every function returns a year fraction as a Python float. ACT/ACT-ICMA needs
the coupon *reference period* (the regular period that contains the accrual
interval), which the schedule builder supplies.
"""
from __future__ import annotations

from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360 = "30/360"          # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"       # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, raw: str) -> "DayCount":
        key = str(raw).strip().upper().replace(" ", "")
        try:
            return _ALIASES[key]
        except KeyError:
            raise ValueError(f"unsupported day count convention: {raw!r}") from None


_ALIASES = {
    "30/360": DayCount.THIRTY_360,
    "30U/360": DayCount.THIRTY_360,
    "BONDBASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360,
    "A360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "A365F": DayCount.ACT_365F,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ICMA": DayCount.ACT_ACT_ICMA,
    "ISMA": DayCount.ACT_ACT_ICMA,
}


def _thirty_360(d1: date, d2: date, european: bool) -> float:
    dd1, dd2 = d1.day, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
    days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
    return days / 360.0


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between ``d1`` and ``d2`` (``d1 <= d2``)."""
    if d2 < d1:
        raise ValueError(f"year_fraction: end {d2} before start {d1}")
    if d1 == d2:
        return 0.0
    if dc is DayCount.THIRTY_360:
        return _thirty_360(d1, d2, european=False)
    if dc is DayCount.THIRTY_E_360:
        return _thirty_360(d1, d2, european=True)
    days = d2.toordinal() - d1.toordinal()
    if dc is DayCount.ACT_360:
        return days / 360.0
    if dc is DayCount.ACT_365F:
        return days / 365.0
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT-ICMA needs a reference period and frequency")
        ref_days = ref_end.toordinal() - ref_start.toordinal()
        return days / (ref_days * frequency)
    raise ValueError(f"unhandled day count {dc}")  # pragma: no cover
