import random
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
import numpy as np
import pytest
from bondpricer import (Bond, DayCount, BDC, price_from_yield, yield_from_clean_price,
                        PortfolioPricer, YieldCurve, price_from_curve, solve_z_spread)
from bondpricer.pricing import PricingError, prepare, price_decimal
from bondpricer.bond import cashflows
from bondpricer.bench import synth_bonds

S = date(2026, 12, 7)


def mk(coupon="0.08", issue=date(2024, 1, 15), mat=date(2030, 1, 15), freq=2,
       dc=DayCount.THIRTY_360, bdc=BDC.UNADJUSTED, **kw):
    return Bond("T", Fraction(coupon), issue, mat, freq, dc, bdc, "WEEKENDS", **kw)


def test_par_bond_on_coupon_date_prices_at_100():
    b = mk("0.10", date(2024, 1, 15), date(2026, 1, 15))
    r = price_from_yield(b, date(2024, 1, 15), 0.10)
    assert r.clean == pytest.approx(100.0, abs=1e-10) and r.accrued == 0.0
    r2 = price_from_yield(b, date(2025, 1, 15), 0.10)   # also a coupon date
    assert r2.clean == pytest.approx(100.0, abs=1e-10)


def test_textbook_ten_pct_two_year_semiannual():
    # 8% semiannual, 2y, yield 10% -> price 96.4540 (classic closed form)
    b = mk("0.08", date(2024, 1, 15), date(2026, 1, 15))
    assert price_from_yield(b, date(2024, 1, 15), 0.10).clean == pytest.approx(96.45402, abs=1e-4)


def test_accrued_midperiod_30_360():
    b = mk("0.08", date(2024, 1, 15), date(2030, 1, 15))
    r = price_from_yield(b, date(2026, 11, 15), 0.08)   # 4 months into 6m period
    assert r.accrued == pytest.approx(100 * 0.08 * 120 / 360, abs=1e-12)
    assert r.dirty == pytest.approx(r.clean + r.accrued)


def test_price_strictly_decreasing_in_yield_and_convex():
    for b in synth_bonds(60, seed=3):
        ys = np.linspace(-0.02, 0.25, 40)
        p = [price_from_yield(b, S, float(y)).dirty for y in ys]
        assert all(p[i] > p[i + 1] for i in range(len(p) - 1))
        assert price_from_yield(b, S, 0.07).convexity > 0


def test_negative_yields_supported():
    b = mk("0.01", date(2024, 1, 15), date(2030, 1, 15))
    r = price_from_yield(b, S, -0.01)
    assert r.clean > 100 + 0
    assert yield_from_clean_price(b, S, r.clean) == pytest.approx(-0.01, abs=1e-10)


def test_yield_price_roundtrip_all_conventions():
    rng = random.Random(11)
    for b in synth_bonds(300, seed=5):
        y = rng.uniform(0.0, 0.2)
        r = price_from_yield(b, S, y)
        assert yield_from_clean_price(b, S, r.clean) == pytest.approx(y, abs=1e-10)


def test_duration_dv01_matches_bump_and_reprice():
    b = mk("0.09", date(2024, 1, 15), date(2033, 1, 15))
    y, h = 0.085, 1e-5
    r = price_from_yield(b, S, y)
    up, dn = price_from_yield(b, S, y + h).dirty, price_from_yield(b, S, y - h).dirty
    assert -(up - dn) / (2 * h) / r.dirty == pytest.approx(r.modified, rel=1e-6)
    assert (up + dn - 2 * r.dirty) / h ** 2 / r.dirty == pytest.approx(r.convexity, rel=1e-4)
    assert r.dv01 == pytest.approx(-(up - dn) / (2 * h) * 1e-4, rel=1e-6)


def test_float_matches_exact_decimal_reference():
    for b in synth_bonds(150, seed=9):
        y = 0.0725
        prep = prepare(b, S)
        dd, dc = price_decimal(prep, Decimal("0.0725"))
        r = price_from_yield(b, S, y)
        assert abs(r.dirty - float(dd)) / float(dd) < 1e-12
        assert abs(r.clean - float(dc)) < 1e-10


def test_vectorised_equals_scalar():
    bonds = synth_bonds(400, seed=21)
    ys = np.random.default_rng(0).uniform(0.01, 0.15, len(bonds))
    pp = PortfolioPricer(bonds, S)
    clean = pp.clean(ys)
    mac, mod, cvx, dv = pp.risk(ys)
    for i in range(0, len(bonds), 7):
        r = price_from_yield(bonds[i], S, float(ys[i]))
        assert clean[i] == pytest.approx(r.clean, rel=1e-12, abs=1e-12)
        assert mod[i] == pytest.approx(r.modified, rel=1e-12)
        assert cvx[i] == pytest.approx(r.convexity, rel=1e-11)
        assert dv[i] == pytest.approx(r.dv01, rel=1e-12)
    ysolved = pp.yields(clean)
    assert np.nanmax(np.abs(ysolved - ys)) < 1e-10


def test_determinism_bitwise_identical_runs():
    bonds = synth_bonds(200, seed=2)
    ys = np.random.default_rng(5).uniform(0.02, 0.12, 200)
    a = PortfolioPricer(bonds, S).clean(ys).tobytes()
    b = PortfolioPricer(synth_bonds(200, seed=2), S).clean(ys).tobytes()
    assert a == b


def test_zero_coupon():
    b = Bond("Z", Fraction(0), date(2025, 12, 15), date(2027, 12, 15), 0,
             DayCount.ACT_365F, BDC.UNADJUSTED, "WEEKENDS")
    r = price_from_yield(b, S, 0.07)
    t = (date(2027, 12, 15) - S).days / 365
    assert r.dirty == pytest.approx(100 / 1.07 ** t, rel=1e-12) and r.accrued == 0
    assert r.macaulay == pytest.approx(t, rel=1e-12)


def test_pull_to_par_without_yield_change():
    b = mk("0.06", date(2024, 1, 15), date(2029, 1, 15))
    p = [price_from_yield(b, d, 0.06).clean for d in (date(2025, 1, 15), date(2027, 1, 15), date(2028, 7, 15))]
    assert all(abs(x - 100) < 1e-9 for x in p)  # at-par stays par on coupon dates
    disc = [price_from_yield(b, d, 0.09).clean for d in (date(2025, 1, 15), date(2027, 1, 15), date(2028, 7, 15))]
    assert disc[0] < disc[1] < disc[2] < 100


def test_settlement_edge_cases():
    b = mk()
    with pytest.raises(PricingError):
        price_from_yield(b, b.maturity, 0.05)
    with pytest.raises(PricingError):
        price_from_yield(b, b.issue - timedelta(days=1), 0.05)
    with pytest.raises(PricingError):
        price_from_yield(b, S, -5.0)
    # settlement on coupon date -> zero accrued; day before maturity works
    assert price_from_yield(b, date(2027, 1, 15), 0.05).accrued == 0
    assert price_from_yield(b, b.maturity - timedelta(days=1), 0.05).clean == pytest.approx(
        100 + 0 + 4 - price_from_yield(b, b.maturity - timedelta(days=1), 0.05).accrued, rel=1e-3)


def test_unattainable_price_raises_and_vector_nan():
    b = mk()
    with pytest.raises(PricingError):
        yield_from_clean_price(b, S, 1e9)
    assert np.isnan(PortfolioPricer([b], S).yields(np.array([1e9]))[0])


def test_cashflows_sum_and_redemption():
    b = mk("0.08", date(2024, 1, 15), date(2026, 1, 15))
    cfs = cashflows(b)
    assert [c for _, c in cfs] == [4, 4, 4, 104]


def test_icma_stub_coupon_less_than_full():
    b = Bond("S", Fraction("0.06"), date(2024, 3, 1), date(2026, 1, 15), 2,
             DayCount.ACT_ACT_ICMA, BDC.UNADJUSTED, "WEEKENDS")
    cfs = [c for _, c in cashflows(b)]
    assert cfs[0] < 3 and cfs[1] == 3


def test_curve_pricing_and_zspread_roundtrip():
    curve = YieldCurve.from_points([[1, 0.05], [5, 0.07], [10, 0.075]])
    b = mk("0.08", date(2024, 1, 15), date(2032, 1, 15))
    _, c0 = price_from_curve(b, S, curve, 0.0)
    _, c1 = price_from_curve(b, S, curve, 0.01)
    assert c1 < c0
    assert solve_z_spread(b, S, curve, c1) == pytest.approx(0.01, abs=1e-10)
    flat = YieldCurve.from_points([[1, 0.06], [30, 0.06]])
    assert curve.zero(0.1) == 0.05 and curve.zero(99) == 0.075 and flat.zero(7) == 0.06
    assert curve.zero(3) == pytest.approx(0.06)


def test_curve_validation():
    with pytest.raises(ValueError):
        YieldCurve.from_points([[1, 0.05], [1, 0.06]])
