"""Closed-form checks: results must equal textbook formulas exactly (to 1e-12)."""
from datetime import date

import numpy as np
import pytest

from bondengine import Bond, DayCount, compile_bond
from bondengine import reference as R
from bondengine.batch import BondBatch


def annuity_price(c, y, n, f):
    """Price per 100 on a coupon date: C/y*(1-(1+y/f)^-n) + 100(1+y/f)^-n."""
    r = y / f
    return 100 * c / f * (1 - (1 + r) ** -n) / r + 100 * (1 + r) ** -n


# 30/360 and ICMA regular periods are exactly 1/f years. ACT/360 and ACT/365F
# coupons vary with period length by design, so a par identity does not hold.
@pytest.mark.parametrize("dc", [DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA])
@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_par_bond_prices_at_100_on_coupon_date(dc, f):
    b = Bond("P", 0.075, date(2020, 1, 15), date(2030, 1, 15), f, dc, end_of_month=False)
    cb = compile_bond(b, date(2024, 1, 15))
    assert R.dirty_price(cb, 0.075) == pytest.approx(100.0, abs=1e-11)


def test_matches_annuity_formula():
    b = Bond("A", 0.0726, date(2023, 2, 6), date(2033, 2, 6), 2, DayCount.THIRTY_360, end_of_month=False)
    cb = compile_bond(b, date(2025, 2, 6))
    for y in (0.01, 0.0688, 0.12, 0.30):
        assert R.dirty_price(cb, y) == pytest.approx(annuity_price(0.0726, y, 16, 2), abs=1e-11)


def test_zero_coupon_closed_form_and_duration():
    b = Bond("Z", 0.0, date(2024, 1, 1), date(2029, 1, 1), 2, DayCount.ACT_365F)
    cb = compile_bond(b, date(2026, 12, 7))
    t = (date(2029, 1, 1) - date(2026, 12, 7)).days / 365
    y = 0.085
    assert R.dirty_price(cb, y) == pytest.approx(100 * (1 + y / 2) ** (-2 * t), abs=1e-12)
    r = BondBatch([cb]).risk(np.array([y]))
    assert r["macaulay_duration"][0] == pytest.approx(t, abs=1e-12)  # zero: Macaulay = maturity
    assert cb.accrued == 0.0


def test_accrued_interest_30_360():
    b = Bond("AI", 0.06, date(2020, 1, 15), date(2030, 1, 15), 2, DayCount.THIRTY_360, end_of_month=False)
    cb = compile_bond(b, date(2025, 4, 10))  # 85 days (30/360) into the period
    assert cb.accrued == pytest.approx(100 * 0.06 * 85 / 360, abs=1e-12)


def test_ytm_recovers_quoted_yield():
    b = Bond("Y", 0.0726, date(2023, 2, 6), date(2033, 2, 6), 2, DayCount.THIRTY_360, end_of_month=False)
    cb = compile_bond(b, date(2026, 12, 7))
    batch = BondBatch([cb])
    p = batch.dirty_from_yield(np.array([0.0688]))
    y, ok = batch.yield_from_dirty(p)
    assert ok[0] and y[0] == pytest.approx(0.0688, abs=1e-13)
