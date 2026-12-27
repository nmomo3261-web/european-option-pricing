"""Unit tests for the Black-Scholes analytical pricer and Greeks."""

import math
import pytest

from option_pricing.black_scholes import (
    black_scholes_greeks,
    black_scholes_price,
    finite_difference_delta_gamma,
    put_call_parity_residual,
)
import implied_volatility

def test_known_reference_prices():
    call = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "call")
    put = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "put")
    assert math.isclose(call, 10.450583572185565, rel_tol=1e-12)
    assert math.isclose(put, 5.573526022256971, rel_tol=1e-12)


@pytest.mark.parametrize("q", [0.0, 0.02, 0.05])
@pytest.mark.parametrize("r", [0.0, 0.03, 0.08])
def test_put_call_parity(r, q):
    residual = put_call_parity_residual(
        spot=110.0, strike=100.0, maturity=0.75, rate=r, volatility=0.25, dividend_yield=q
    )
    assert abs(residual) < 1e-11


def test_boundary_cases():
    assert black_scholes_price(120.0, 100.0, 0.0, 0.05, 0.20, "call") == 20.0
    assert black_scholes_price(80.0, 100.0, 0.0, 0.05, 0.20, "put") == 20.0
    assert black_scholes_price(120.0, 100.0, 0.0, 0.05, 0.20, "put") == 0.0

    call_zero_vol = black_scholes_price(105.0, 100.0, 1.0, 0.05, 0.0, "call")
    expected = max(105.0 - 100.0 * math.exp(-0.05), 0.0)
    assert math.isclose(call_zero_vol, expected, rel_tol=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_match_finite_differences(option_type):
    params = {
        "spot": 102.0,
        "strike": 100.0,
        "maturity": 0.5,
        "rate": 0.04,
        "volatility": 0.22,
        "option_type": option_type,
        "dividend_yield": 0.01,
    }
    greeks = black_scholes_greeks(**params)
    delta_fd, gamma_fd = finite_difference_delta_gamma(**params, rel_bump=1e-4)

    assert math.isclose(greeks["delta"], delta_fd, rel_tol=1e-7)
    assert math.isclose(greeks["gamma"], gamma_fd, rel_tol=1e-6)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        black_scholes_price(-1.0, 100.0, 1.0, 0.05, 0.20, "call")
    with pytest.raises(ValueError):
        black_scholes_price(100.0, 100.0, -0.1, 0.05, 0.20, "call")
    with pytest.raises(ValueError):
        black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "asian")  # type: ignore[arg-type]
""" le test d 'aller retour"""       
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_volatility_roundtrip(option_type):
    sigma_true = 0.27
    price = black_scholes_price(
        spot=105.0,
        strike=100.0,
        maturity=0.8,
        rate=0.03,
        volatility=sigma_true,
        option_type=option_type,
        dividend_yield=0.01,
    )
    sigma_hat = implied_volatility(
        price=price,
        spot=105.0,
        strike=100.0,
        maturity=0.8,
        rate=0.03,
        option_type=option_type,
        dividend_yield=0.01,
    )
    assert math.isclose(sigma_hat, sigma_true, rel_tol=1e-8)        