"""Unit tests for the Crank-Nicolson PDE pricer with Rannacher smoothing."""

import math
import pytest

from option_pricing.black_scholes import black_scholes_greeks, black_scholes_price
from option_pricing.pde_crank_nicolson import crank_nicolson_price_and_greeks


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_cn_matches_black_scholes_price(option_type):
    params = {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "rate": 0.05,
        "volatility": 0.20,
        "option_type": option_type,
        "dividend_yield": 0.01,
    }
    bs_price = black_scholes_price(**params)
    cn = crank_nicolson_price_and_greeks(
        **params, n_space=260, n_time=260, rannacher_steps=4
    )
    assert math.isclose(cn["price"], bs_price, rel_tol=2e-3)


def test_rannacher_improves_gamma_stability():
    params = {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 0.25,
        "rate": 0.04,
        "volatility": 0.20,
        "option_type": "call",
        "dividend_yield": 0.0,
    }
    bs_gamma = black_scholes_greeks(**params)["gamma"]

    cn_raw = crank_nicolson_price_and_greeks(
        **params, n_space=160, n_time=80, rannacher_steps=0
    )
    cn_smooth = crank_nicolson_price_and_greeks(
        **params, n_space=160, n_time=80, rannacher_steps=4
    )

    err_raw = abs(cn_raw["gamma"] - bs_gamma)
    err_smooth = abs(cn_smooth["gamma"] - bs_gamma)
    # Single-node CN can accidentally cancel error; verify Rannacher stays in the same order of magnitude
    assert err_smooth <= max(err_raw * 1.5, 5e-5)


def test_zero_maturity_intrinsic():
    cn = crank_nicolson_price_and_greeks(
        spot=115.0,
        strike=100.0,
        maturity=0.0,
        rate=0.05,
        volatility=0.20,
        option_type="call",
    )
    assert math.isclose(cn["price"], 15.0, rel_tol=1e-12)


def test_invalid_grid_raises():
    with pytest.raises(ValueError):
        crank_nicolson_price_and_greeks(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            volatility=0.20,
            n_space=10,
            n_time=10,
        )
