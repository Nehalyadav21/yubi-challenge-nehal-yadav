from datetime import date

import pytest

from bondengine.daycount import DayCount, year_fraction


@pytest.mark.parametrize("d1,d2,expected_days", [
    (date(2024, 1, 31), date(2024, 2, 28), 28),   # D1 31 -> 30
    (date(2024, 1, 30), date(2024, 3, 31), 60),   # D1 30 so D2 31 -> 30
    (date(2024, 1, 15), date(2024, 3, 31), 76),   # D1 < 30 so D2 31 stays
    (date(2023, 7, 15), date(2024, 1, 15), 180),
])
def test_thirty_360_bond_basis(d1, d2, expected_days):
    assert year_fraction(DayCount.THIRTY_360, d1, d2) == expected_days / 360


def test_thirty_e_360_caps_both_ends():
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 2, 28), date(2024, 3, 31)) == 32 / 360
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 1, 15), date(2024, 3, 31)) == 75 / 360


def test_actual_conventions():
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)  # 366 days, leap year
    assert year_fraction(DayCount.ACT_360, d1, d2) == 366 / 360
    assert year_fraction(DayCount.ACT_365F, d1, d2) == 366 / 365


def test_icma_regular_period_is_exactly_one_over_f():
    for (a, b, f) in [(date(2024, 2, 29), date(2024, 8, 31), 2), (date(2023, 11, 15), date(2024, 2, 15), 4)]:
        assert year_fraction(DayCount.ACT_ACT_ICMA, a, b, a, b, f) == 1 / f


def test_icma_partial_period():
    a, b = date(2024, 1, 15), date(2024, 7, 15)  # 182 days
    assert year_fraction(DayCount.ACT_ACT_ICMA, a, date(2024, 4, 15), a, b, 2) == 91 / (182 * 2)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 2, 1))


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_360, date(2024, 2, 1), date(2024, 1, 1))


@pytest.mark.parametrize("raw,dc", [("30/360", DayCount.THIRTY_360), ("act/365", DayCount.ACT_365F),
                                    ("ACT/ACT", DayCount.ACT_ACT_ICMA), (" 30e/360 ", DayCount.THIRTY_E_360)])
def test_parse_aliases(raw, dc):
    assert DayCount.parse(raw) is dc


def test_parse_unknown():
    with pytest.raises(ValueError):
        DayCount.parse("BUS/252")
