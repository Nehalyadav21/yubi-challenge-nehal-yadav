"""Coupon schedule generation and per-settlement cash-flow compilation.

Schedule rule (matches market practice and QuantLib ``DateGeneration.Backward``):
dates are rolled *backward* from maturity in steps of 12/frequency months, each
computed directly from maturity (``maturity - k*step``) so month-end clipping
never drifts. If the issue date is not on the grid, the first period is a short
front stub whose ACT/ACT-ICMA reference period is the notional regular period
ending on the first coupon date.

All amounts are per 100 of face value.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from .dates import add_months
from .daycount import DayCount, year_fraction
from .termsheet import Bond, TermSheetError

REDEMPTION = 100.0


@dataclass(frozen=True, slots=True)
class Period:
    start: date
    end: date
    ref_start: date
    ref_end: date

    @property
    def is_regular(self) -> bool:
        return self.start == self.ref_start


@lru_cache(maxsize=131_072)
def build_periods(issue: date, maturity: date, frequency: int, end_of_month: bool) -> tuple[Period, ...]:
    """Accrual periods from issue to maturity. Cached: many bonds share a grid."""
    step = 12 // frequency
    grid = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, end_of_month)
        if d <= issue:
            break
        grid.append(d)
        k += 1
    grid.append(issue)
    grid.reverse()

    periods = []
    for i in range(len(grid) - 1):
        start, end = grid[i], grid[i + 1]
        ref_start = start
        if i == 0:
            notional = add_months(end, -step, end_of_month)
            if notional < start:  # short front stub -> notional reference period
                ref_start = notional
        periods.append(Period(start, end, ref_start, end))
    return tuple(periods)


@dataclass(frozen=True, slots=True)
class CompiledBond:
    """Everything the numerical kernels need, for one bond at one settlement date."""

    bond: Bond
    settlement: date
    amounts: tuple[float, ...]    # cash flow per 100 face (coupon [+ redemption])
    times: tuple[float, ...]      # bond-day-count years from settlement (yield discounting)
    taus: tuple[float, ...]       # ACT/365F years from settlement (curve discounting)
    pay_dates: tuple[date, ...]
    accrued: float                # accrued interest per 100 face
    period_coupon: float          # full coupon of the current period per 100 face
    prev_coupon: date
    next_coupon: date


def compile_bond(bond: Bond, settlement: date) -> CompiledBond:
    if settlement < bond.issue_date:
        raise TermSheetError(f"{bond.bond_id}: settlement {settlement} before issue {bond.issue_date}")
    if settlement >= bond.maturity_date:
        raise TermSheetError(f"{bond.bond_id}: settlement {settlement} on/after maturity {bond.maturity_date}")

    periods = build_periods(bond.issue_date, bond.maturity_date, bond.frequency, bond.end_of_month)
    dc: DayCount = bond.day_count
    f = bond.frequency
    c = bond.coupon_rate

    # first period whose end is strictly after settlement: a coupon paid ON the
    # settlement date belongs to the seller and is excluded.
    idx = 0
    while periods[idx].end <= settlement:
        idx += 1
    cur = periods[idx]

    accrued = REDEMPTION * c * year_fraction(dc, cur.start, settlement, cur.ref_start, cur.ref_end, f)

    amounts: list[float] = []
    times: list[float] = []
    taus: list[float] = []
    pay_dates: list[date] = []
    t = 0.0
    s_ord = settlement.toordinal()
    for j, p in enumerate(periods[idx:]):
        full = year_fraction(dc, p.start, p.end, p.ref_start, p.ref_end, f)
        if j == 0:
            # Time to the first coupon = full period minus the accrued part.
            # NOT year_fraction(settlement, end): 30/360 is not additive across
            # a 31st (yf(a,c) != yf(a,b) + yf(b,c)), and the direct form makes
            # accrued + remaining != one full period. See SUBMISSION.md §8.
            t += full - year_fraction(dc, p.start, settlement, p.ref_start, p.ref_end, f)
        else:
            t += full
        amounts.append(REDEMPTION * c * full)
        times.append(t)
        taus.append((p.end.toordinal() - s_ord) / 365.0)
        pay_dates.append(p.end)
    amounts[-1] += REDEMPTION

    period_coupon = REDEMPTION * c * year_fraction(dc, cur.start, cur.end, cur.ref_start, cur.ref_end, f)
    return CompiledBond(
        bond=bond,
        settlement=settlement,
        amounts=tuple(amounts),
        times=tuple(times),
        taus=tuple(taus),
        pay_dates=tuple(pay_dates),
        accrued=accrued,
        period_coupon=period_coupon,
        prev_coupon=cur.start,
        next_coupon=cur.end,
    )
