"""Property-based invariants over randomly generated term sheets (Hypothesis)."""
import math

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine import reference as R
from bondengine.batch import BondBatch
from conftest import compiled_bonds, yields


@given(compiled_bonds(), yields, yields)
def test_price_strictly_decreasing_in_yield(cb, y1, y2):
    assume(abs(y1 - y2) > 1e-6)
    lo, hi = min(y1, y2), max(y1, y2)
    assert R.dirty_price(cb, lo) > R.dirty_price(cb, hi)


@given(compiled_bonds(), yields)
def test_price_yield_round_trip(cb, y):
    b = BondBatch([cb])
    p = b.dirty_from_yield(np.array([y]))
    y2, ok = b.yield_from_dirty(p)
    assert ok[0]
    assert abs(y2[0] - y) <= 1e-10 * max(1.0, abs(y))


@given(compiled_bonds())
def test_accrued_bounded_by_period_coupon(cb):
    assert 0.0 <= cb.accrued <= cb.period_coupon + 1e-12


@given(compiled_bonds())
def test_zero_yield_price_equals_undiscounted_cashflows(cb):
    assert R.dirty_price(cb, 0.0) == math.fsum(cb.amounts) or \
        abs(R.dirty_price(cb, 0.0) - math.fsum(cb.amounts)) <= 1e-12 * math.fsum(cb.amounts)


@given(compiled_bonds())
def test_cashflow_times_positive_and_increasing(cb):
    assert cb.times[0] > 0
    assert all(b > a for a, b in zip(cb.times, cb.times[1:]))
    assert all(a >= 0 for a in cb.amounts) and cb.amounts[-1] >= 100.0


@given(compiled_bonds(), yields)
def test_analytic_risk_matches_finite_difference(cb, y):
    b = BondBatch([cb])
    h = 1e-5
    p0, pu, pd = (R.dirty_price(cb, v) for v in (y, y + h, y - h))
    r = b.risk(np.array([y]))
    fd_dur = -(pu - pd) / (2 * h) / p0
    fd_conv = (pu - 2 * p0 + pd) / (h * h) / p0
    assert abs(r["modified_duration"][0] - fd_dur) <= 1e-6 * max(1.0, fd_dur)
    assert abs(r["convexity"][0] - fd_conv) <= 1e-3 * max(1.0, fd_conv)
    assert r["convexity"][0] > 0  # option-free bonds are convex


@given(compiled_bonds(), yields)
def test_vectorised_matches_scalar_reference(cb, y):
    v = BondBatch([cb]).dirty_from_yield(np.array([y]))[0]
    s = R.dirty_price(cb, y)
    assert abs(v - s) <= 1e-12 * max(1.0, s)


@given(st.lists(st.tuples(compiled_bonds(), yields), min_size=2, max_size=25), st.randoms(use_true_random=False))
def test_batch_results_bit_identical_regardless_of_order_and_batching(items, rnd):
    """Determinism: a bond's price must not depend on its neighbours, its row
    position or the padded width of the batch."""
    cbs = [c for c, _ in items]
    ys = np.array([y for _, y in items])
    full = BondBatch(cbs).dirty_from_yield(ys)
    perm = list(range(len(cbs)))
    rnd.shuffle(perm)
    shuffled = BondBatch([cbs[i] for i in perm]).dirty_from_yield(ys[perm])
    singles = np.array([BondBatch([c]).dirty_from_yield(ys[i:i + 1])[0] for i, c in enumerate(cbs)])
    assert np.array_equal(full[perm], shuffled)  # bitwise
    assert np.array_equal(full, singles)         # bitwise


@given(compiled_bonds(min_coupon=0.001), yields)
def test_dirty_equals_clean_plus_accrued_through_pipeline(cb, y):
    from bondengine.engine import price_rows
    b = cb.bond
    row = {"bond_id": "X", "face_value": 100, "coupon_rate": b.coupon_rate, "issue_date": b.issue_date.isoformat(),
           "maturity_date": b.maturity_date.isoformat(), "frequency": b.frequency, "day_count": b.day_count.value,
           "settlement_date": cb.settlement.isoformat(), "quote_type": "YIELD", "quote_value": y,
           "end_of_month": str(b.end_of_month)}
    (res,) = price_rows([row])
    assert res.status == "OK", res.error
    v = res.values
    assert v["dirty_price"] == v["clean_price"] + v["accrued_interest"] or \
        abs(v["dirty_price"] - v["clean_price"] - v["accrued_interest"]) <= 1e-12 * v["dirty_price"]
