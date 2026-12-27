"""Crank-Nicolson PDE solver with Rannacher smoothing for European options."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.linalg import solve_banded

from option_pricing.black_scholes import _validate_inputs, _validate_option_type

OptionType = Literal["call", "put"]


def _tridiagonal_step_matrix(
    n: int,
    dt: float,
    dx: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    theta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build interior spatial operator L and implicit matrix (I - theta*dt*L)."""
    sigma2 = volatility * volatility
    drift = rate - dividend_yield - 0.5 * sigma2

    alpha = 0.5 * sigma2 / (dx * dx)
    beta = drift / (2.0 * dx)

    lower = alpha - beta
    diag = -2.0 * alpha - rate
    upper = alpha + beta

    # Build L as dense only for small/medium clarity or banded directly
    sub_l = np.full(n - 1, lower, dtype=float)
    main_l = np.full(n, diag, dtype=float)
    sup_l = np.full(n - 1, upper, dtype=float)

    # Implicit matrix A = I - theta * dt * L
    a_sub = -theta * dt * sub_l
    a_main = 1.0 - theta * dt * main_l
    a_sup = -theta * dt * sup_l

    # Explicit matrix B = I + (1 - theta) * dt * L
    b_sub = (1.0 - theta) * dt * sub_l
    b_main = 1.0 + (1.0 - theta) * dt * main_l
    b_sup = (1.0 - theta) * dt * sup_l

    return (a_sub, a_main, a_sup), (b_sub, b_main, b_sup)


def _solve_banded_tridiag(
    sub: np.ndarray, main: np.ndarray, sup: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    n = main.size
    ab = np.zeros((3, n), dtype=float)
    if n > 1:
        ab[0, 1:] = sup
        ab[2, :-1] = sub
    ab[1, :] = main
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False)


def crank_nicolson_price_and_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    n_space: int = 240,
    n_time: int = 240,
    n_std: float = 5.0,
    rannacher_steps: int = 4,
) -> dict[str, object]:
    """Price a European option and compute grid Delta/Gamma via CN + Rannacher."""
    _validate_inputs(spot, strike, maturity, rate, volatility, dividend_yield)
    opt = _validate_option_type(option_type)

    if maturity == 0.0:
        disc_r = math.exp(-rate * 0.0)
        disc_q = math.exp(-dividend_yield * 0.0)
        intrinsic = (
            max(spot * disc_q - strike * disc_r, 0.0)
            if opt == "call"
            else max(strike * disc_r - spot * disc_q, 0.0)
        )
        return {"price": intrinsic, "spot_grid": np.array([spot]), "values": np.array([intrinsic])}

    if volatility == 0.0:
        raise ValueError("PDE solver requires strictly positive volatility.")
    if n_space < 20 or n_time < 10:
        raise ValueError("n_space must be >= 20 and n_time must be >= 10.")

    drift = rate - dividend_yield - 0.5 * volatility * volatility
    half_width = n_std * volatility * math.sqrt(maturity)
    x_center = math.log(spot)
    x_min = x_center - half_width
    x_max = x_center + half_width

    x_grid = np.linspace(x_min, x_max, n_space + 1)
    dx = float(x_grid[1] - x_grid[0])
    s_grid = np.exp(x_grid)

    if opt == "call":
        values = np.maximum(s_grid - strike, 0.0)
    else:
        values = np.maximum(strike - s_grid, 0.0)

    # Build time schedule: Rannacher implicit half-steps at the start, then CN
    r_steps = max(0, min(rannacher_steps, n_time))
    dt_base = maturity / n_time
    schedule: list[tuple[float, float]] = []
    if r_steps > 0:
        half_dt = 0.5 * dt_base
        for _ in range(2 * r_steps):
            schedule.append((half_dt, 1.0))
    remaining_time = maturity - sum(dt for dt, _ in schedule)
    n_cn = max(1, int(round(remaining_time / dt_base))) if remaining_time > 0 else 0
    if n_cn > 0:
        dt_cn = remaining_time / n_cn
        for _ in range(n_cn):
            schedule.append((dt_cn, 0.5))

    tau = 0.0
    n_int = n_space - 1
    for dt, theta in schedule:
        tau += dt
        (a_sub, a_main, a_sup), (b_sub, b_main, b_sup) = _tridiagonal_step_matrix(
            n=n_int,
            dt=dt,
            dx=dx,
            rate=rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
            theta=theta,
        )

        # Explicit RHS on interior nodes
        v_int = values[1:-1]
        rhs = b_main * v_int
        if n_int > 1:
            rhs[1:] += b_sub * values[1:-2]
            rhs[:-1] += b_sup * values[2:-1]

        # Dirichlet boundary values at remaining time-to-maturity tau
        if opt == "call":
            bc_low = 0.0
            bc_high = math.exp(-dividend_yield * tau) * math.exp(x_max) - math.exp(-rate * tau) * strike
        else:
            bc_low = math.exp(-rate * tau) * strike - math.exp(-dividend_yield * tau) * math.exp(x_min)
            bc_high = 0.0

        # Move boundary terms to LHS/RHS
        alpha = 0.5 * volatility * volatility / (dx * dx)
        beta = drift / (2.0 * dx)
        lower = alpha - beta
        upper = alpha + beta

        rhs[0] += (1.0 - theta) * dt * lower * bc_low + theta * dt * lower * bc_low
        rhs[-1] += (1.0 - theta) * dt * upper * bc_high + theta * dt * upper * bc_high

        next_int = _solve_banded_tridiag(a_sub, a_main, a_sup, rhs)
        values = np.concatenate(([bc_low], next_int, [bc_high]))

    price = float(np.interp(math.log(spot), x_grid, values))

    # Central finite differences on log-spot grid around x_center
    idx = int(np.argmin(np.abs(x_grid - x_center)))
    idx = max(1, min(n_space - 1, idx))
    s_mid = s_grid[idx]
    dv_dx = (values[idx + 1] - values[idx - 1]) / (2.0 * dx)
    d2v_dx2 = (values[idx + 1] - 2.0 * values[idx] + values[idx - 1]) / (dx * dx)
    delta = float(dv_dx / s_mid)
    gamma = float((d2v_dx2 - dv_dx) / (s_mid * s_mid))

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "spot_grid": s_grid,
        "values": values,
    }