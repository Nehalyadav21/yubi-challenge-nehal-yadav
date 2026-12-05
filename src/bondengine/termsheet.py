"""Validated bond term sheet."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .daycount import DayCount

VALID_FREQUENCIES = (1, 2, 4, 12)


class TermSheetError(ValueError):
    """Raised when a term sheet or quote is invalid. Never silently patched."""


@dataclass(frozen=True, slots=True)
class Bond:
    bond_id: str
    coupon_rate: float          # annual, decimal (0.0725 = 7.25%)
    issue_date: date
    maturity_date: date
    frequency: int              # coupons per year
    day_count: DayCount
    face_value: float = 100.0
    end_of_month: bool = True

    def __post_init__(self) -> None:
        if self.frequency not in VALID_FREQUENCIES:
            raise TermSheetError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}")
        if not (0.0 <= self.coupon_rate <= 1.0):
            raise TermSheetError(f"{self.bond_id}: coupon_rate must be in [0, 1] (decimal)")
        if self.coupon_rate != self.coupon_rate:  # NaN
            raise TermSheetError(f"{self.bond_id}: coupon_rate is NaN")
        if not (self.face_value > 0.0) or self.face_value == float("inf"):
            raise TermSheetError(f"{self.bond_id}: face_value must be positive and finite")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError(f"{self.bond_id}: maturity must be after issue")
