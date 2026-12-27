"""Static no-arbitrage checks for European option prices and strike curves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from option_pricing.black_scholes import _validate_inputs, _validate_option_type, OptionType


@dataclass(frozen=True)
class ArbitrageReport:
    """Summary of static no-arbitrage violations."""

    passed: bool
    violations: list[str]


def option_bounds(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Return static no-arbitrage lower and upper bounds for a European option."""
    _validate_inputs(spot, strike, maturity, rate, volatility=0.2, dividend_yield=dividend_yield)
    opt = _validate_option_type(option_type)

    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend_yield * maturity)
    fwd_spot = spot * disc_q
    disc_strike = strike * disc_r

    if opt == "call":
        return max(fwd_spot - disc_strike, 0.0), fwd_spot
    return max(disc_strike - fwd_spot, 0.0), disc_strike


def check_bounds(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-8,
) -> bool:
    """Check whether an option price lies within static no-arbitrage bounds."""
    low, high = option_bounds(spot, strike, maturity, rate, option_type, dividend_yield)
    return (low - tol) <= price <= (high + tol)


def put_call_parity_residual(
    call_price: float,
    put_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend_yield: float = 0.0,
) -> float:
    """Return signed parity residual (C - P) - (S0*e^{-qT} - K*e^{-rT})."""
    _validate_inputs(spot, strike, maturity, rate, volatility=0.2, dividend_yield=dividend_yield)
    lhs = call_price - put_price
    rhs = spot * math.exp(-dividend_yield * maturity) - strike * math.exp(-rate * maturity)
    return float(lhs - rhs)


def check_strike_curve_arbitrage(
    strikes: Sequence[float],
    prices: Sequence[float],
    option_type: OptionType = "call",
    tol: float = 1e-8,
) -> ArbitrageReport:
    """Check monotonicity and convexity (butterfly spreads) across strikes."""
    opt = _validate_option_type(option_type)
    k = np.asarray(strikes, dtype=float)
    v = np.asarray(prices, dtype=float)

    if k.ndim != 1 or v.ndim != 1 or k.size != v.size or k.size < 2:
        raise ValueError("strikes and prices must be 1D sequences of equal length >= 2.")
    if not np.all(np.diff(k) > 0.0):
        raise ValueError("strikes must be strictly increasing.")

    violations: list[str] = []
    dv = np.diff(v)

    if opt == "call":
        if np.any(dv > tol):
            violations.append("Call prices must be non-increasing in strike.")
    else:
        if np.any(dv < -tol):
            violations.append("Put prices must be non-decreasing in strike.")

    if k.size >= 3:
        # Non-uniform butterfly convexity check
        dk_prev = k[1:-1] - k[:-2]
        dk_next = k[2:] - k[1:-1]
        slope_left = (v[1:-1] - v[:-2]) / dk_prev
        slope_right = (v[2:] - v[1:-1]) / dk_next
        if np.any(slope_right - slope_left < -tol):
            violations.append("Option prices must be convex in strike (butterfly arbitrage).")

    return ArbitrageReport(passed=len(violations) == 0, violations=violations)
