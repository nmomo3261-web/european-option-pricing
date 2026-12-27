"""Unit tests for static no-arbitrage checks."""

import math
import pytest

from option_pricing.arbitrage import (
    check_bounds,
    check_strike_curve_arbitrage,
    option_bounds,
    put_call_parity_residual,
)
from option_pricing.black_scholes import black_scholes_price


def test_bs_prices_satisfy_bounds_and_parity():
    params = dict(spot=100.0, strike=105.0, maturity=1.0, rate=0.04, dividend_yield=0.01)
    call_p = black_scholes_price(**params, volatility=0.22, option_type="call")
    put_p = black_scholes_price(**params, volatility=0.22, option_type="put")

    assert check_bounds(call_p, **params, option_type="call")
    assert check_bounds(put_p, **params, option_type="put")
    assert math.isclose(put_call_parity_residual(call_p, put_p, **params), 0.0, abs_tol=1e-12)


def test_bounds_reject_violated_prices():
    low, high = option_bounds(100.0, 100.0, 1.0, 0.05, option_type="call")
    assert not check_bounds(low - 0.5, 100.0, 100.0, 1.0, 0.05, option_type="call")
    assert not check_bounds(high + 0.5, 100.0, 100.0, 1.0, 0.05, option_type="call")


def test_call_curve_convexity_and_butterfly_violation():
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    valid_calls = [
        black_scholes_price(100.0, k, 0.5, 0.03, 0.25, option_type="call") for k in strikes
    ]
    report_ok = check_strike_curve_arbitrage(strikes, valid_calls, option_type="call")
    assert report_ok.passed
    assert report_ok.violations == []

    # Inject a butterfly arbitrage violation at K=100
    broken_calls = list(valid_calls)
    broken_calls[2] = valid_calls[2] + 2.0
    report_bad = check_strike_curve_arbitrage(strikes, broken_calls, option_type="call")
    assert not report_bad.passed
    assert any("butterfly" in v.lower() for v in report_bad.violations)


def test_strike_curve_requires_strictly_increasing_strikes():
    with pytest.raises(ValueError):
        check_strike_curve_arbitrage([100.0, 100.0], [10.0, 9.0], option_type="call")
