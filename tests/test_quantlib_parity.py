"""Exact numerical parity against QuantLib (industry-standard C++ library).

QuantLib is a *test-only* dependency used as an independent oracle; the engine
itself never imports it.
"""
import pytest
from hypothesis import given, settings

from bondengine import DayCount
from bondengine import reference as R
from conftest import compiled_bonds, yields

ql = pytest.importorskip("QuantLib")

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def _qd(d):
    return ql.Date(d.day, d.month, d.year)


def _ql_bond(b):
    sch = ql.Schedule(_qd(b.issue_date), _qd(b.maturity_date), ql.Period(FREQ[b.frequency]), ql.NullCalendar(),
                      ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, b.end_of_month)
    dc = {
        DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        # reference periods come from each coupon (ICMA notional period for stubs)
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[b.day_count]
    return ql.FixedRateBond(0, 100.0, sch, [b.coupon_rate], dc), dc


@settings(max_examples=500)
@given(compiled_bonds(), yields)
def test_dirty_price_and_accrued_match_quantlib(cb, y):
    b = cb.bond
    ql.Settings.instance().evaluationDate = _qd(cb.settlement)
    bond, dc = _ql_bond(b)
    s = _qd(cb.settlement)
    ai = ql.BondFunctions.accruedAmount(bond, s)
    dirty = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, FREQ[b.frequency], s) + ai
    assert abs(cb.accrued - ai) <= 1e-9
    assert abs(R.dirty_price(cb, y) - dirty) <= 1e-9 * max(1.0, dirty)


@settings(max_examples=200)
@given(compiled_bonds(min_coupon=0.001), yields)
def test_duration_matches_quantlib(cb, y):
    import numpy as np
    from bondengine.batch import BondBatch
    b = cb.bond
    ql.Settings.instance().evaluationDate = _qd(cb.settlement)
    bond, dc = _ql_bond(b)
    rate = ql.InterestRate(y, dc, ql.Compounded, FREQ[b.frequency])
    s = _qd(cb.settlement)
    r = BondBatch([cb]).risk(np.array([y]))
    assert r["modified_duration"][0] == pytest.approx(ql.BondFunctions.duration(bond, rate, ql.Duration.Modified, s), rel=1e-9, abs=1e-9)
    assert r["convexity"][0] == pytest.approx(ql.BondFunctions.convexity(bond, rate, s), rel=1e-8, abs=1e-8)
