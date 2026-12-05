from datetime import date

import pytest

from bondengine import Bond, DayCount, TermSheetError, build_periods, compile_bond


def _bond(**kw):
    base = dict(bond_id="B", coupon_rate=0.06, issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15),
                frequency=2, day_count=DayCount.THIRTY_360, end_of_month=False)
    base.update(kw)
    return Bond(**base)


def test_regular_semiannual_grid():
    p = build_periods(date(2020, 1, 15), date(2030, 1, 15), 2, False)
    assert len(p) == 20
    assert all(x.is_regular for x in p)
    assert all(a.end == b.start for a, b in zip(p, p[1:]))  # contiguous, no gaps/overlaps


def test_short_front_stub_has_notional_reference_period():
    p = build_periods(date(2020, 3, 1), date(2030, 1, 15), 2, False)
    assert p[0].start == date(2020, 3, 1) and p[0].end == date(2020, 7, 15)
    assert p[0].ref_start == date(2020, 1, 15) and not p[0].is_regular
    assert all(x.is_regular for x in p[1:])


def test_end_of_month_rule():
    p = build_periods(date(2024, 2, 29), date(2034, 2, 28), 2, True)
    assert {x.end.day for x in p} <= {28, 29, 31}
    assert date(2033, 8, 31) in [x.end for x in p]


def test_no_month_end_drift_without_eom():
    # each date is maturity - k*6M, so 31 Aug never decays to 28 Aug
    p = build_periods(date(2020, 8, 31), date(2025, 8, 31), 2, False)
    ends = [x.end for x in p]
    assert date(2024, 8, 31) in ends and date(2025, 2, 28) in ends


def test_settlement_on_coupon_date_excludes_that_coupon():
    cb = compile_bond(_bond(), date(2025, 1, 15))
    assert cb.accrued == 0.0
    assert cb.pay_dates[0] == date(2025, 7, 15)
    assert len(cb.amounts) == 10


def test_cashflows_sum_to_coupons_plus_redemption():
    cb = compile_bond(_bond(), date(2020, 1, 15))
    assert sum(cb.amounts) == pytest.approx(100 + 20 * 3.0, abs=1e-12)
    assert cb.amounts[-1] == pytest.approx(103.0, abs=1e-12)


def test_settlement_on_issue_and_day_before_maturity():
    b = _bond()
    assert compile_bond(b, b.issue_date).accrued == 0.0
    last = compile_bond(b, date(2030, 1, 14))
    assert len(last.amounts) == 1 and last.amounts[0] == pytest.approx(103.0)


@pytest.mark.parametrize("settle", [date(2019, 12, 31), date(2030, 1, 15), date(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(TermSheetError):
        compile_bond(_bond(), settle)


@pytest.mark.parametrize("kw", [dict(frequency=3), dict(coupon_rate=-0.01), dict(coupon_rate=1.5),
                                dict(face_value=0.0), dict(maturity_date=date(2019, 1, 1)),
                                dict(coupon_rate=float("nan"))])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(TermSheetError):
        _bond(**kw)
