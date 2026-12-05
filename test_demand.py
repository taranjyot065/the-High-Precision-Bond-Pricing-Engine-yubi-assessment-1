import numpy as np
import pytest
from bondpricer import fit_constant_elasticity, fit_logistic, LogisticDemand


def test_recovers_constant_elasticity():
    rng = np.random.default_rng(0)
    p = np.linspace(90, 110, 200)
    q = 5e6 * p ** -12.0 * np.exp(rng.normal(0, 0.01, p.size))
    fit = fit_constant_elasticity(p, q)
    assert fit["elasticity"] == pytest.approx(-12.0, abs=0.1) and fit["r2"] > 0.99


def test_logistic_recovery_and_revenue_max_is_unit_elasticity():
    true = LogisticDemand(100.0, 0.4, 101.0)
    p = np.linspace(95, 108, 40)
    q = np.array([true.quantity(x) for x in p])
    fit = fit_logistic(p, q, qmax=100.0)
    assert fit.a == pytest.approx(0.4, rel=1e-6) and fit.p0 == pytest.approx(101.0, rel=1e-6)
    pstar = fit.revenue_max_price()
    assert fit.elasticity(pstar) == pytest.approx(-1.0, abs=1e-6)
    # revenue really peaks there
    rev = lambda x: x * fit.quantity(x)
    assert rev(pstar) >= rev(pstar * 0.99) and rev(pstar) >= rev(pstar * 1.01)


def test_demand_is_monotone_decreasing_and_no_overflow():
    d = LogisticDemand(10, 2.0, 100)
    assert d.quantity(1e6) == 0.0 and d.quantity(-1e6) == pytest.approx(10)
    assert d.quantity(99) > d.quantity(100) > d.quantity(101)


def test_input_validation():
    with pytest.raises(ValueError):
        fit_constant_elasticity([1, 2], [1, 2])
    with pytest.raises(ValueError):
        fit_constant_elasticity([1, 2, 3], [1, 0, 2])
    with pytest.raises(ValueError):
        fit_logistic([1, 2, 3], [1, 2, 3], qmax=2.5)
