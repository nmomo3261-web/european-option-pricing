"""Analytical European option pricing, Greeks, and parity checks under Black-Scholes."""

from __future__ import annotations
from scipy.optimize import brentq

import math
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _validate_inputs(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> None:
    values = (spot, strike, maturity, rate, volatility, dividend_yield)
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in values):
        raise ValueError("All inputs must be finite real numbers.")
    if spot <= 0.0:
        raise ValueError("spot must be strictly positive.")
    if strike <= 0.0:
        raise ValueError("strike must be strictly positive.")
    if maturity < 0.0:
        raise ValueError("maturity must be non-negative.")
    if volatility < 0.0:
        raise ValueError("volatility must be non-negative.")


def _validate_option_type(option_type: str) -> OptionType:
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    return option_type  # type: ignore[return-value]


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
) -> tuple[float, float]:
    sqrt_t = math.sqrt(maturity)
    vol_sqrt_t = volatility * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * maturity
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Compute the Black-Scholes price of a European call or put option."""
    _validate_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    opt = _validate_option_type(option_type)

    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)

    if maturity == 0.0 or volatility == 0.0:
        forward_spot = spot * disc_q
        discounted_strike = strike * disc_r
        if opt == "call":
            return max(forward_spot - discounted_strike, 0.0)
        return max(discounted_strike - forward_spot, 0.0)

    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility, dividend_yield)

    if opt == "call":
        return float(spot * disc_q * norm.cdf(d1) - strike * disc_r * norm.cdf(d2))
    return float(strike * disc_r * norm.cdf(-d2) - spot * disc_q * norm.cdf(-d1))


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> dict[str, float]:
    """Compute Delta, Gamma, Vega, Theta (annualized), and Rho under Black-Scholes."""
    _validate_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    opt = _validate_option_type(option_type)

    if maturity <= 0.0 or volatility <= 0.0:
        raise ValueError("Greeks require strictly positive maturity and volatility.")

    sqrt_t = math.sqrt(maturity)
    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility, dividend_yield)

    pdf_d1 = float(norm.pdf(d1))
    gamma = float(disc_q * pdf_d1 / (spot * volatility * sqrt_t))
    vega = float(spot * disc_q * pdf_d1 * sqrt_t)

    if opt == "call":
        delta = float(disc_q * norm.cdf(d1))
        theta = float(
            -spot * disc_q * pdf_d1 * volatility / (2.0 * sqrt_t)
            - rate * strike * disc_r * norm.cdf(d2)
            + dividend_yield * spot * disc_q * norm.cdf(d1)
        )
        rho = float(maturity * strike * disc_r * norm.cdf(d2))
    else:
        delta = float(disc_q * (norm.cdf(d1) - 1.0))
        theta = float(
            -spot * disc_q * pdf_d1 * volatility / (2.0 * sqrt_t)
            + rate * strike * disc_r * norm.cdf(-d2)
            - dividend_yield * spot * disc_q * norm.cdf(-d1)
        )
        rho = float(-maturity * strike * disc_r * norm.cdf(-d2))

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def put_call_parity_residual(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """Return (C - P) - (S*exp(-q*T) - K*exp(-r*T)); should be ~0 under no arbitrage."""
    call = black_scholes_price(
        spot, strike, maturity, rate, volatility, "call", dividend_yield
    )
    put = black_scholes_price(
        spot, strike, maturity, rate, volatility, "put", dividend_yield
    )
    rhs = spot * math.exp(-dividend_yield * maturity) - strike * math.exp(-rate * maturity)
    return (call - put) - rhs


def finite_difference_delta_gamma(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    rel_bump: float = 1e-4,
) -> tuple[float, float]:
    """Central finite-difference approximations for Delta and Gamma."""
    h = spot * rel_bump
    v_up = black_scholes_price(
        spot + h, strike, maturity, rate, volatility, option_type, dividend_yield
    )
    v_mid = black_scholes_price(
        spot, strike, maturity, rate, volatility, option_type, dividend_yield
    )
    v_dn = black_scholes_price(
        spot - h, strike, maturity, rate, volatility, option_type, dividend_yield
    )
    delta_fd = (v_up - v_dn) / (2.0 * h)
    gamma_fd = (v_up - 2.0 * v_mid + v_dn) / (h * h)
    return float(np.float64(delta_fd)), float(np.float64(gamma_fd))
    """volatility"""
    def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Invert Black-Scholes price for implied volatility using Brent bracketing."""
    _validate_inputs(spot, strike, maturity, rate, volatility=0.2, dividend_yield=dividend_yield)
    opt = _validate_option_type(option_type)

    if not (isinstance(price, (int, float)) and math.isfinite(float(price))):
        raise ValueError("price must be a finite real number.")
    if maturity == 0.0:
        raise ValueError("Implied volatility is undefined at zero maturity.")

    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)
    forward_spot = spot * disc_q
    discounted_strike = strike * disc_r

    lower_bound = (
        max(forward_spot - discounted_strike, 0.0)
        if opt == "call"
        else max(discounted_strike - forward_spot, 0.0)
    )
    upper_bound = forward_spot if opt == "call" else discounted_strike

    if price < lower_bound - 1e-12 or price > upper_bound + 1e-12:
        raise ValueError("price violates static no-arbitrage bounds.")

    vol_low, vol_high = 1e-6, 5.0
    f_low = black_scholes_price(spot, strike, maturity, rate, vol_low, opt, dividend_yield) - price
    if abs(f_low) <= tol:
        return vol_low

    f_high = black_scholes_price(spot, strike, maturity, rate, vol_high, opt, dividend_yield) - price
    if f_low * f_high > 0.0:
        raise ValueError("Could not bracket implied volatility in [1e-6, 5.0].")

    def objective(vol: float) -> float:
        return black_scholes_price(spot, strike, maturity, rate, vol, opt, dividend_yield) - price

    return float(brentq(objective, vol_low, vol_high, xtol=tol, maxiter=max_iter))