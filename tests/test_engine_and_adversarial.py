"""Pipeline behaviour: fault isolation, determinism, adversarial inputs."""
import csv
import random
from datetime import date

import numpy as np
import pytest

from bondengine import Bond, DayCount, ZeroCurve, compile_bond
from bondengine.batch import BondBatch
from bondengine.engine import price_rows, read_csv, write_results
from bondengine.generator import generate

GOOD = {"bond_id": "G", "face_value": "1000", "coupon_rate": "0.07", "issue_date": "2020-01-15",
        "maturity_date": "2030-01-15", "frequency": "2", "day_count": "30/360",
        "settlement_date": "2026-12-07", "quote_type": "YIELD", "quote_value": "0.065"}
CURVE = ZeroCurve([0.5, 1, 5, 10, 30], [0.065, 0.066, 0.069, 0.0705, 0.072])


def row(**kw):
    r = dict(GOOD)
    r.update(kw)
    return r


@pytest.mark.parametrize("bad", [
    dict(day_count="BUS/252"), dict(frequency="3"), dict(frequency="2.5"), dict(coupon_rate="abc"),
    dict(coupon_rate="inf"), dict(quote_value="nan"), dict(issue_date="2020-13-01"),
    dict(maturity_date="2019-01-01"), dict(settlement_date="2031-01-01"), dict(quote_type="OAS"),
    dict(quote_type="CLEAN_PRICE", quote_value="-1"), dict(quote_value="-2.0"), dict(face_value="0"),
    dict(quote_type="CURVE_SPREAD", quote_value="100"), dict(coupon_rate=""),
])
def test_bad_rows_are_isolated_and_good_rows_still_priced(bad):
    res = price_rows([row(bond_id="A"), row(bond_id="BAD", **bad), row(bond_id="C")])
    assert [r.status for r in res] == ["OK", "ERROR", "OK"]
    assert res[1].error
    assert res[0].values["dirty_price"] == res[2].values["dirty_price"]


def test_zero_coupon_given_as_numeric_zero_is_not_treated_as_missing():
    # regression: `value or ""` used to turn coupon_rate=0.0 into "missing field"
    (r,) = price_rows([row(coupon_rate=0.0)])
    assert r.status == "OK" and r.values["accrued_interest"] == 0.0


def test_unreachable_price_reports_error_not_crash():
    # one day before maturity, a clean price of 60 needs a yield beyond any cap
    r = price_rows([row(settlement_date="2030-01-14", quote_type="CLEAN_PRICE", quote_value="60")])[0]
    assert r.status == "ERROR" and "solver" in r.error


@pytest.mark.parametrize("y", [-1.999, -0.5, 0.0, 5.0, 50.0])
def test_extreme_but_valid_yields_stay_finite(y):
    r = price_rows([row(quote_value=str(y))])[0]
    assert r.status == "OK"
    assert all(np.isfinite(v) for k, v in r.values.items() if isinstance(v, float) and k != "z_spread_bps")


def test_century_bond_monthly_coupons():
    r = price_rows([row(issue_date="2000-03-31", maturity_date="2100-03-31", frequency="12",
                        day_count="ACT/ACT-ICMA", end_of_month="true")])[0]
    assert r.status == "OK" and r.values["n_cashflows"] > 800


def test_output_is_deterministic_and_order_independent(tmp_path):
    rows = generate(400, seed=3)
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    write_results(a, price_rows(rows, CURVE))
    write_results(b, price_rows(rows, CURVE, chunk=7))  # different chunking
    assert a.read_bytes() == b.read_bytes()

    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    by_id = {r.bond_id: r.values for r in price_rows(shuffled, CURVE)}
    for r in price_rows(rows, CURVE):
        assert by_id[r.bond_id] == r.values


def test_clean_price_quote_is_reproduced_exactly():
    r = price_rows([row(quote_type="CLEAN_PRICE", quote_value="101.85")])[0]
    assert r.values["clean_price"] == pytest.approx(101.85, abs=1e-12)


def test_z_spread_round_trip():
    r = price_rows([row(quote_type="CURVE_SPREAD", quote_value="185.5")], CURVE)[0]
    assert r.values["z_spread_bps"] == pytest.approx(185.5, abs=1e-8)


def test_z_spread_zero_on_curve_price():
    b = Bond("Z", 0.05, date(2020, 1, 15), date(2030, 1, 15), 2, DayCount.ACT_365F)
    batch = BondBatch([compile_bond(b, date(2026, 12, 7))])
    p = batch.dirty_from_curve(CURVE, np.array([0.0]))
    s, ok = batch.z_spread(CURVE, p)
    assert ok[0] and abs(s[0]) < 1e-12


def test_coupon_date_crossing_dirty_drops_by_coupon_clean_is_continuous():
    b = Bond("X", 0.08, date(2020, 1, 15), date(2030, 1, 15), 2, DayCount.THIRTY_360, end_of_month=False)
    before = compile_bond(b, date(2025, 7, 14))
    on = compile_bond(b, date(2025, 7, 15))
    batch = BondBatch([before, on])
    d = batch.dirty_from_yield(np.array([0.07, 0.07]))
    clean = d - batch.accrued
    assert d[0] - d[1] == pytest.approx(4.0, abs=0.05)       # coupon paid out (minus 1 day of carry)
    assert abs(clean[0] - clean[1]) < 0.01                    # no jump in clean price


def test_end_to_end_csv_round_trip(tmp_path):
    src = tmp_path / "in.csv"
    with open(src, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(GOOD))
        w.writeheader()
        w.writerow(GOOD)
    out = tmp_path / "out.csv"
    write_results(out, price_rows(read_csv(src)))
    (rec,) = list(csv.DictReader(open(out)))
    assert rec["status"] == "OK" and float(rec["ytm"]) == pytest.approx(0.065, abs=1e-10)


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve([1, 1, 2], [0.05, 0.05, 0.05])
    with pytest.raises(ValueError):
        ZeroCurve([0, 1], [0.05, 0.05])


def test_zero_time_to_maturity_under_30e360_flags_yield_undefined():
    # 30 Dec -> 31 Dec is 0 days under 30E/360: price cannot depend on yield
    r = price_rows([row(maturity_date="2030-12-31", issue_date="2020-12-31", day_count="30E/360",
                        settlement_date="2030-12-30", quote_type="CLEAN_PRICE", quote_value="100")])[0]
    assert r.status == "ERROR" and "undefined" in r.error
    ok = price_rows([row(maturity_date="2030-12-31", issue_date="2020-12-31", day_count="30E/360",
                         settlement_date="2030-12-30")])[0]
    assert ok.status == "OK"  # pricing from a yield is still well defined
