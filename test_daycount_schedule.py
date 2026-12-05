from datetime import date
from fractions import Fraction
import pytest
from bondpricer import DayCount, year_fraction, BDC, get_calendar, Calendar
from bondpricer.schedule import add_months, build_periods


def test_act_act_isda_textbook():
    # 2003-11-01 -> 2004-05-01 : 61/365 + 121/366
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert yf == Fraction(61, 365) + Fraction(121, 366)
    assert float(yf) == pytest.approx(0.497724, abs=1e-6)


def test_30_360_variants_month_end():
    a, b = date(2024, 1, 31), date(2024, 3, 31)
    assert year_fraction(DayCount.THIRTY_360, a, b) == Fraction(60, 360)
    assert year_fraction(DayCount.THIRTY_E_360, a, b) == Fraction(60, 360)
    # US rule: d2=31 only clamps when d1>=30
    assert year_fraction(DayCount.THIRTY_360, date(2024, 1, 15), b) == Fraction(76, 360)
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 1, 15), b) == Fraction(75, 360)


def test_act_basis():
    s, e = date(2024, 2, 1), date(2024, 3, 1)
    assert year_fraction(DayCount.ACT_360, s, e) == Fraction(29, 360)
    assert year_fraction(DayCount.ACT_365F, s, e) == Fraction(29, 365)


def test_icma_full_period_is_exactly_one_over_freq():
    s, e = date(2024, 2, 29), date(2024, 8, 29)
    yf = year_fraction(DayCount.ACT_ACT_ICMA, s, e, ref_start=s, ref_end=e, freq=2)
    assert yf == Fraction(1, 2)


def test_negative_interval_rejected():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_360, date(2024, 2, 2), date(2024, 2, 1))


def test_add_months_eom_and_leap():
    assert add_months(date(2024, 8, 31), -6, eom=True) == date(2024, 2, 29)
    assert add_months(date(2024, 8, 31), -6, eom=False) == date(2024, 2, 29)
    assert add_months(date(2023, 8, 30), -6, eom=False) == date(2023, 2, 28)
    assert add_months(date(2023, 8, 31), -6, eom=True) == date(2023, 2, 28)
    assert add_months(date(2023, 2, 28), 6, eom=True) == date(2023, 8, 31)


def test_bdc_modified_following_does_not_cross_month():
    cal = Calendar("T")
    sat = date(2024, 3, 30)  # Saturday, next biz day is Mon Apr 1
    assert cal.adjust(sat, BDC.FOLLOWING) == date(2024, 4, 1)
    assert cal.adjust(sat, BDC.MODIFIED_FOLLOWING) == date(2024, 3, 29)
    assert cal.adjust(sat, BDC.PRECEDING) == date(2024, 3, 29)
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat


def test_holiday_skipped():
    cal = get_calendar("INDIA")
    d = date(2026, 8, 15)  # Saturday anyway; use Jan 26 2026 (Monday holiday)
    assert cal.adjust(date(2026, 1, 26), BDC.FOLLOWING) == date(2026, 1, 27)


def test_schedule_regular_and_stub():
    cal = get_calendar("WEEKENDS")
    ps = build_periods(date(2024, 1, 15), date(2026, 1, 15), 2, False, cal, BDC.UNADJUSTED)
    assert len(ps) == 4 and ps[0].start == date(2024, 1, 15) and ps[-1].end == date(2026, 1, 15)
    stub = build_periods(date(2024, 3, 1), date(2026, 1, 15), 2, False, cal, BDC.UNADJUSTED)
    assert stub[0].start == date(2024, 3, 1) and stub[0].end == date(2024, 7, 15)
    assert stub[0].ref_start == date(2024, 1, 15)   # notional regular period
    # contiguous, no gaps
    assert all(a.end == b.start for a, b in zip(stub, stub[1:]))


def test_schedule_invalid():
    cal = get_calendar("WEEKENDS")
    with pytest.raises(ValueError):
        build_periods(date(2025, 1, 1), date(2024, 1, 1), 2, False, cal, BDC.FOLLOWING)
    with pytest.raises(ValueError):
        build_periods(date(2024, 1, 1), date(2025, 1, 1), 5, False, cal, BDC.FOLLOWING)
