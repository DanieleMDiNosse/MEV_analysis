"""
Shared Uniswap-v3 and Section 3 theory helpers.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import pandas as pd


Q96 = 2 ** 96


def sqrtp_q96_to_float(sqrt_q96: float) -> float:
    """
    Convert a Q64.96 square-root price to a float.

    Parameters
    ----------
    sqrt_q96:
        Square-root price encoded in Q64.96 fixed-point format.

    Returns
    -------
    float
        The decoded square-root price.

    Notes
    -----
    This conversion is used throughout the repo to map on-chain state into the
    paper's continuous formulas.

    Examples
    --------
    >>> sqrtp_q96_to_float(2 ** 96)
    1.0
    """
    return float(sqrt_q96) / Q96


def price_from_sqrtq96(sqrt_q96: float) -> float:
    """
    Convert a Q64.96 square-root price into a spot price.

    Parameters
    ----------
    sqrt_q96:
        Square-root price encoded in Q64.96 fixed-point format.

    Returns
    -------
    float
        Spot price `P`.

    Notes
    -----
    The mapping is `P = (sqrt(P))^2`.

    Examples
    --------
    >>> price_from_sqrtq96(2 ** 96)
    1.0
    """
    sqrt_price = sqrtp_q96_to_float(sqrt_q96)
    return sqrt_price * sqrt_price


def virtual_xy_from_L_sqrt(L: float, sqrt_q96: float) -> Tuple[float, float]:
    """
    Map active liquidity and price into v2-like virtual reserves.

    Parameters
    ----------
    L:
        Active liquidity.
    sqrt_q96:
        Square-root price encoded in Q64.96.

    Returns
    -------
    tuple[float, float]
        Virtual reserves `(x, y)` with `x = L / sqrt(P)` and `y = L * sqrt(P)`.

    Notes
    -----
    Invalid or non-positive inputs return `(nan, nan)` so downstream analysis
    can fail softly on incomplete rows.

    Examples
    --------
    >>> virtual_xy_from_L_sqrt(1.0, 2 ** 96)
    (1.0, 1.0)
    """
    sqrt_price = sqrtp_q96_to_float(sqrt_q96)
    if sqrt_price <= 0 or np.isnan(sqrt_price) or np.isnan(L):
        return (np.nan, np.nan)
    return (L / sqrt_price, L * sqrt_price)


def price_impact_x2y(r: float, sigma_x_gross: float) -> float:
    """
    Compute theoretical price impact for an `x -> y` victim swap.

    Parameters
    ----------
    r:
        Effective post-fee factor `1 - f`.
    sigma_x_gross:
        Normalized gross input size in token-x units.

    Returns
    -------
    float
        Price impact implied by the single-tick model.

    Notes
    -----
    Implements the paper formula `I = 1 / (1 + r sigma)^2 - 1`.

    Examples
    --------
    >>> round(price_impact_x2y(0.9995, 0.01), 6)
    -0.019694
    """
    return 1.0 / (1.0 + r * sigma_x_gross) ** 2 - 1.0


def price_impact_y2x(r: float, sigma_y_gross: float) -> float:
    """
    Compute theoretical price impact for a `y -> x` victim swap.

    Parameters
    ----------
    r:
        Effective post-fee factor `1 - f`.
    sigma_y_gross:
        Normalized gross input size in token-y units.

    Returns
    -------
    float
        Price impact implied by the single-tick model.

    Notes
    -----
    Implements the paper formula `I = (1 + r sigma)^2 - 1`.

    Examples
    --------
    >>> round(price_impact_y2x(0.9995, 0.01), 6)
    0.02009
    """
    return (1.0 + r * sigma_y_gross) ** 2 - 1.0


def backrun_sigma_min(r: float) -> float:
    """
    Compute the back-run viability threshold.

    Parameters
    ----------
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Minimum normalized victim size needed for a profitable back-run.

    Notes
    -----
    Implements paper Eq. (13): `(1 / sqrt(r) - 1) / r`.

    Examples
    --------
    >>> round(backrun_sigma_min(0.9995), 8)
    0.00025016
    """
    return (1.0 / math.sqrt(r) - 1.0) / r


def backrun_opt_profit_base(base_reserve: float, r: float, sigma_native_gross: float) -> float:
    """
    Compute the optimal back-run profit in the victim input token.

    Parameters
    ----------
    base_reserve:
        Pre-trade reserve in the victim input token units.
    r:
        Effective post-fee factor `1 - f`.
    sigma_native_gross:
        Normalized gross victim input size.

    Returns
    -------
    float
        Optimal theoretical back-run profit in native token units.

    Notes
    -----
    This implements the constrained optimum from the paper:
    `base * [sqrt(r) * (1 + r*sigma) - 1]_+^2 / (r * (1 + r*sigma))`.
    Invalid inputs return `nan` instead of raising.

    Examples
    --------
    >>> round(backrun_opt_profit_base(100.0, 0.9995, 0.01), 6)
    0.009402
    """
    u = 1.0 + r * sigma_native_gross
    if not (
        np.isfinite(base_reserve)
        and base_reserve >= 0.0
        and np.isfinite(sigma_native_gross)
        and sigma_native_gross >= 0.0
        and np.isfinite(r)
        and r > 0.0
        and u > 0.0
    ):
        return float("nan")
    profitable_edge = max(0.0, math.sqrt(r) * u - 1.0)
    return base_reserve * profitable_edge * profitable_edge / (r * u)


def jit_profit_normalized(alpha: float, sigma_gross: float, r: float) -> float:
    """
    Compute normalized JIT profit for a fixed liquidity-size parameter.

    Parameters
    ----------
    alpha:
        Added liquidity/reserve multiple relative to the base active liquidity.
    sigma_gross:
        Normalized gross victim input size.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Normalized JIT profit in units of the input-token reserve.

    Notes
    -----
    Implements the corrected Section 3 formula
    `alpha/(1+alpha)*sigma - alpha*r*sigma/(1+alpha+r*sigma)`.
    Invalid or negative inputs return `nan`.

    Examples
    --------
    >>> round(jit_profit_normalized(1.0, 0.01, 0.9995), 8)
    2.735e-05
    """
    if (
        not np.isfinite(alpha)
        or not np.isfinite(sigma_gross)
        or not np.isfinite(r)
        or alpha < 0.0
        or sigma_gross < 0.0
        or r <= 0.0
    ):
        return float("nan")
    denominator = 1.0 + alpha + r * sigma_gross
    if denominator <= 0.0:
        return float("nan")
    return (
        alpha * sigma_gross / (1.0 + alpha)
        - alpha * r * sigma_gross / denominator
    )


def jit_profit_star_normalized(sigma_gross: float, r: float, alpha_max: float) -> float:
    """
    Maximize normalized JIT profit over a bounded liquidity-size interval.

    Parameters
    ----------
    sigma_gross:
        Normalized gross victim input size.
    r:
        Effective post-fee factor `1 - f`.
    alpha_max:
        Upper bound for the JIT liquidity-size parameter.

    Returns
    -------
    float
        Maximum normalized JIT profit over `0 <= alpha <= alpha_max`.

    Notes
    -----
    The corrected paper comparison uses this bounded optimum rather than the
    fee-only limit `sigma*f`. The first-order condition has at most one interior
    candidate, so checking `{0, alpha_max, alpha_hat}` is sufficient.

    Examples
    --------
    >>> jit_profit_star_normalized(0.0, 0.9995, 1.0)
    0.0
    >>> jit_profit_star_normalized(0.01, 0.9995, 1.0) >= 0.0
    True
    """
    if (
        not np.isfinite(sigma_gross)
        or not np.isfinite(r)
        or not np.isfinite(alpha_max)
        or sigma_gross < 0.0
        or r <= 0.0
        or alpha_max < 0.0
    ):
        return float("nan")

    candidates = [0.0, float(alpha_max)]
    if sigma_gross > 0.0:
        q = math.sqrt(r * (1.0 + r * sigma_gross))
        if q > 1.0:
            alpha_hat = r * sigma_gross / (q - 1.0) - 1.0
            if 0.0 <= alpha_hat <= alpha_max:
                candidates.append(alpha_hat)

    values = [jit_profit_normalized(alpha, sigma_gross, r) for alpha in candidates]
    finite_values = [value for value in values if np.isfinite(value)]
    return max(finite_values) if finite_values else float("nan")


def eps_max_under_slippage(sigma_gross: float, gamma: float, r: float) -> float:
    """
    Compute the maximum sandwich front-run size under a slippage guard.

    Parameters
    ----------
    sigma_gross:
        Normalized gross victim size.
    gamma:
        Victim slippage tolerance in fractional units.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Maximum feasible normalized attacker size.

    Notes
    -----
    `gamma` is clipped to `[0, 1)`; `gamma >= 1` returns `inf`.

    Examples
    --------
    >>> round(eps_max_under_slippage(0.01, 0.01, 0.9995), 6)
    0.005145
    """
    if gamma >= 1.0:
        return float("inf")
    if gamma < 0.0:
        gamma = 0.0
    a_term = (r * sigma_gross) ** 2
    b_term = 4.0 * (1.0 + r * sigma_gross) / (1.0 - gamma)
    return max(0.0, ((-r * sigma_gross + math.sqrt(a_term + b_term)) / 2.0 - 1.0) / r)


def sandwich_sigma_min(eps_gross: float, r: float) -> float:
    """
    Compute the profitability threshold for a fixed classical sandwich size.

    Parameters
    ----------
    eps_gross:
        Normalized gross attacker front-run size.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Minimum normalized victim size above which the fixed sandwich is
        strictly profitable.

    Notes
    -----
    Implements the corrected paper formula for `eps > 0`:
    `(0.5 * (eps + sqrt(eps^2 + 4*(1+r*eps)/r^2)) - 1 - r*eps) / r`.
    A zero front-run has zero profit for every `sigma`, so `eps <= 0` returns
    `inf`; the right-limit as `eps -> 0+` is `(1-r)/r^2`.

    Examples
    --------
    >>> round(sandwich_sigma_min(0.01, 0.9995), 6)
    0.000506
    """
    if not np.isfinite(eps_gross) or not np.isfinite(r) or r <= 0.0:
        return float("nan")
    if eps_gross <= 0.0:
        return float("inf")
    root = math.sqrt(eps_gross * eps_gross + 4.0 * (1.0 + r * eps_gross) / (r * r))
    return (0.5 * (eps_gross + root) - 1.0 - r * eps_gross) / r


def eps_max_under_slippage_jit(sigma_gross: float, gamma: float, r: float, alpha: float) -> float:
    """
    Compute the maximum attacker size for the mixed JIT-sandwich strategy.

    Parameters
    ----------
    sigma_gross:
        Normalized gross victim size.
    gamma:
        Victim slippage tolerance in fractional units.
    r:
        Effective post-fee factor `1 - f`.
    alpha:
        Attacker liquidity share parameter from the paper.

    Returns
    -------
    float
        Maximum feasible normalized attacker size for the mixed strategy.

    Notes
    -----
    Invalid `alpha` values are clipped to zero. This implements the JIT-adjusted
    slippage constraint used in the existing repo and paper.

    Examples
    --------
    >>> round(eps_max_under_slippage_jit(0.01, 0.01, 0.9995, 1.0), 6)
    0.419182
    """
    if gamma >= 1.0:
        return float("inf")
    if gamma < 0.0:
        gamma = 0.0
    if not np.isfinite(alpha) or alpha < 0.0:
        alpha = 0.0
    if not np.isfinite(sigma_gross) or sigma_gross < 0.0 or not np.isfinite(r) or r <= 0.0:
        return float("nan")

    a_term = (r * sigma_gross) ** 2
    b_term = 4.0 * (1.0 + r * sigma_gross) * (1.0 + alpha) ** 2 / (1.0 - gamma)
    numerator = -r * sigma_gross + math.sqrt(a_term + b_term)
    denominator = 2.0 * (1.0 + alpha)
    return max(0.0, (numerator / denominator - 1.0) / r)


def evaluate_eps_max_series(sigmas: pd.Series, gamma: float, r: float) -> pd.Series:
    """
    Apply the classical slippage envelope to a pandas series.

    Parameters
    ----------
    sigmas:
        Series of normalized victim sizes.
    gamma:
        Victim slippage tolerance.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    pandas.Series
        Element-wise `eps_max_under_slippage` values.

    Notes
    -----
    This helper keeps the pandas-facing API in one place for scripts and tests.

    Examples
    --------
    >>> evaluate_eps_max_series(pd.Series([0.01]), 0.01, 0.9995).shape[0]
    1
    """
    return pd.Series(
        [eps_max_under_slippage(float(sigma), gamma, r) for sigma in sigmas],
        index=sigmas.index,
    )


def evaluate_eps_max_series_jit(sigmas: pd.Series, gamma: float, r: float, alphas: pd.Series) -> pd.Series:
    """
    Apply the mixed-strategy slippage envelope to pandas series inputs.

    Parameters
    ----------
    sigmas:
        Series of normalized victim sizes.
    gamma:
        Victim slippage tolerance.
    r:
        Effective post-fee factor `1 - f`.
    alphas:
        Series of attacker liquidity-share parameters.

    Returns
    -------
    pandas.Series
        Element-wise `eps_max_under_slippage_jit` values.

    Notes
    -----
    Inputs are aligned by index order, matching how tidy datasets are processed.

    Examples
    --------
    >>> evaluate_eps_max_series_jit(pd.Series([0.01]), 0.01, 0.9995, pd.Series([1.0])).shape[0]
    1
    """
    sigma_values = sigmas.astype(float)
    alpha_values = alphas.astype(float)
    out = [
        eps_max_under_slippage_jit(float(sigma), gamma, r, float(alpha))
        for sigma, alpha in zip(sigma_values, alpha_values)
    ]
    return pd.Series(out, index=sigma_values.index)


def sandwich_profit_normalized(eps_gross: float, sigma_gross: float, r: float) -> float:
    """
    Compute normalized sandwich profit for fixed attacker and victim sizes.

    Parameters
    ----------
    eps_gross:
        Normalized gross attacker front-run size.
    sigma_gross:
        Normalized gross victim size.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Normalized sandwich profit.

    Notes
    -----
    Negative attacker sizes return `nan`. The implementation matches the
    existing repo formulas used for empirical/theory comparisons.

    Examples
    --------
    >>> round(sandwich_profit_normalized(0.01, 0.02, 0.9995), 6)
    0.000386
    """
    if eps_gross < 0:
        return float("nan")
    numerator = r * r * eps_gross * (1.0 + r * eps_gross + r * sigma_gross) ** 2
    denominator = (1.0 + r * eps_gross) + r * r * eps_gross * (1.0 + r * eps_gross + r * sigma_gross)
    if denominator == 0:
        return float("nan")
    return numerator / denominator - eps_gross


def mixed_theta_self(eps_gross: float, alpha: float, sigma_gross: float, r: float) -> float:
    """
    Compute the self-funded residual back-run amount for a mixed bundle.

    Parameters
    ----------
    eps_gross:
        Normalized gross attacker front-run size.
    alpha:
        Added liquidity/reserve multiple relative to the base active liquidity.
    sigma_gross:
        Normalized gross victim input size.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        `theta_self = Delta y_br_self / y0` for an `X -> Y` normalized bundle.

    Notes
    -----
    The mixed self-funded strategy is well defined only when this value is
    strictly positive. Invalid or negative inputs return `nan`.

    Examples
    --------
    >>> mixed_theta_self(0.01, 1.0, 0.01, 0.9995) > 0
    True
    """
    if (
        not np.isfinite(eps_gross)
        or not np.isfinite(alpha)
        or not np.isfinite(sigma_gross)
        or not np.isfinite(r)
        or eps_gross < 0.0
        or alpha < 0.0
        or sigma_gross < 0.0
        or r <= 0.0
    ):
        return float("nan")
    front_scale = 1.0 + r * eps_gross
    denominator = front_scale * (1.0 + alpha) + r * sigma_gross
    if front_scale <= 0.0 or denominator <= 0.0:
        return float("nan")
    return r / front_scale * (eps_gross - alpha * sigma_gross / denominator)


def mixed_profit_normalized(eps_gross: float, alpha: float, sigma_gross: float, r: float) -> float:
    """
    Compute normalized self-funded mixed JIT+sandwich profit.

    Parameters
    ----------
    eps_gross:
        Normalized gross attacker front-run size.
    alpha:
        Added liquidity/reserve multiple relative to the base active liquidity.
    sigma_gross:
        Normalized gross victim input size.
    r:
        Effective post-fee factor `1 - f`.

    Returns
    -------
    float
        Normalized mixed-strategy profit when `theta_self > 0`; otherwise `nan`.

    Notes
    -----
    This implements the corrected self-funded formula from the paper. The JIT
    token-Y inventory is already absorbed into `theta_self`, so no separate
    mark-to-market term is added.

    Examples
    --------
    >>> mixed_profit_normalized(0.01, 1.0, 0.01, 0.9995) > 0
    True
    """
    theta = mixed_theta_self(eps_gross, alpha, sigma_gross, r)
    if not np.isfinite(theta) or theta <= 0.0:
        return float("nan")

    common = (1.0 + r * eps_gross) * (1.0 + alpha) + r * sigma_gross
    numerator = common * common * r * theta
    denominator = (1.0 + alpha) * ((1.0 + alpha) + common * r * theta)
    if denominator == 0.0:
        return float("nan")
    return numerator / denominator - eps_gross + alpha * sigma_gross / (1.0 + alpha)


def _sandwich_unbounded_upper(sigma_gross: float, r: float) -> float:
    """Find a finite search interval for an unbounded-slippage sandwich."""
    upper = max(1.0, float(abs(sigma_gross)), 1e-9)
    for _ in range(100):
        profit_upper = sandwich_profit_normalized(upper, sigma_gross, r)
        if np.isfinite(profit_upper) and profit_upper <= 0.0:
            return upper
        upper *= 2.0
    return upper


def _maximize_sandwich_bounded(
    sigma_gross: float,
    r: float,
    upper: float,
    *,
    grid_n: int,
) -> Tuple[float, float]:
    """Maximize sandwich profit on a finite interval with grid plus ternary refinement."""
    if not np.isfinite(upper) or upper <= 0.0:
        return (0.0, 0.0)

    grid = np.linspace(0.0, upper, int(max(2, grid_n)))
    profits = np.array([sandwich_profit_normalized(eps, sigma_gross, r) for eps in grid], dtype=float)
    if not np.isfinite(profits).any():
        return (0.0, 0.0)
    idx = int(np.nanargmax(profits))
    lo = float(grid[max(0, idx - 1)])
    hi = float(grid[min(len(grid) - 1, idx + 1)])

    # The single-pool sandwich objective is single-peaked in the economically
    # relevant region.  Refining the best grid cell prevents coarse-grid bias,
    # especially when gamma >= 1 and the feasible interval is effectively
    # unbounded.
    for _ in range(80):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        if sandwich_profit_normalized(left, sigma_gross, r) < sandwich_profit_normalized(right, sigma_gross, r):
            lo = left
        else:
            hi = right
    eps_star = 0.5 * (lo + hi)
    pi_star = sandwich_profit_normalized(eps_star, sigma_gross, r)
    if not np.isfinite(pi_star) or pi_star < 0.0:
        return (0.0, 0.0)
    return (float(eps_star), float(pi_star))


def sandwich_profit_star(
    sigma_gross: float,
    r: float,
    gamma: float,
    grid_n: int = 512,
) -> Tuple[float, float]:
    """
    Maximize normalized sandwich profit under slippage constraints.

    Parameters
    ----------
    sigma_gross:
        Normalized gross victim size.
    r:
        Effective post-fee factor `1 - f`.
    gamma:
        Victim slippage tolerance.
    grid_n:
        Number of grid points used before local refinement.

    Returns
    -------
    tuple[float, float]
        `(eps_star, pi_star)` maximizing normalized sandwich profit.

    Notes
    -----
    Finite slippage caps are searched on `[0, eps_max]`.  When `gamma >= 1`,
    the victim min-out constraint is non-binding and `eps_max` is infinite; in
    that case the routine first finds a finite interval whose endpoint has
    non-positive profit and then refines the maximum inside that interval.

    Examples
    --------
    >>> eps_star, pi_star = sandwich_profit_star(0.02, 0.9995, 0.01, grid_n=32)
    >>> eps_star >= 0 and pi_star >= 0
    True
    >>> sandwich_profit_star(0.02, 0.9995, 1.0, grid_n=32)[1] > 0
    True
    """
    if not np.isfinite(sigma_gross) or sigma_gross < 0.0 or not np.isfinite(r) or r <= 0.0:
        return (0.0, 0.0)
    eps_max = eps_max_under_slippage(sigma_gross, gamma, r)
    if eps_max <= 0:
        return (0.0, 0.0)
    if np.isinf(eps_max):
        eps_max = _sandwich_unbounded_upper(sigma_gross, r)
    elif not np.isfinite(eps_max):
        return (0.0, 0.0)

    return _maximize_sandwich_bounded(sigma_gross, r, eps_max, grid_n=grid_n)


def sigma_star_backrun_vs_jit(
    f: float,
    phi: float,
    r: float,
    alpha_max: float = 1.0,
    max_sigma: float = 1_000.0,
) -> Optional[float]:
    """
    Compute a corrected numerical crossover between back-run and JIT profitability.

    Parameters
    ----------
    f:
        Pool fee fraction.
    phi:
        Gas spread per reserve, `(G_JIT - G_backrun) / x0`.
    r:
        Effective post-fee factor `1 - f`.
    alpha_max:
        Upper bound for the JIT liquidity-size parameter.
    max_sigma:
        Largest normalized victim size searched for a crossing.

    Returns
    -------
    float | None
        First positive numerical crossover when one exists, else `None`.

    Notes
    -----
    The older closed form compared the back-run optimum with the fee-only JIT
    limit `sigma*f`. The corrected comparison uses
    `jit_profit_star_normalized(sigma, r, alpha_max)` and the constrained
    back-run optimum with the positive part.

    Examples
    --------
    >>> sigma_star_backrun_vs_jit(0.0005, 0.0, 0.9995, alpha_max=1.0) is not None
    True
    """
    del f  # Kept for backward-compatible call sites; `r` carries the fee.
    if (
        not np.isfinite(phi)
        or not np.isfinite(r)
        or not np.isfinite(alpha_max)
        or not np.isfinite(max_sigma)
        or r <= 0.0
        or alpha_max < 0.0
        or max_sigma <= 0.0
    ):
        return None

    def spread(sigma: float) -> float:
        jit_value = jit_profit_star_normalized(sigma, r, alpha_max)
        br_value = backrun_opt_profit_base(1.0, r, sigma)
        return jit_value - phi - br_value

    grid = np.geomspace(1e-12, max_sigma, 512)
    previous_sigma = 0.0
    previous_value = spread(previous_sigma)

    for sigma in grid:
        value = spread(float(sigma))
        if not (np.isfinite(previous_value) and np.isfinite(value)):
            previous_sigma = float(sigma)
            previous_value = value
            continue
        if previous_value == 0.0 and previous_sigma > 0.0:
            return previous_sigma
        if value == 0.0:
            return float(sigma)
        if previous_value * value < 0.0:
            lo, hi = previous_sigma, float(sigma)
            flo = previous_value
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fmid = spread(mid)
                if not np.isfinite(fmid):
                    break
                if fmid == 0.0:
                    return mid
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fmid
                if abs(hi - lo) <= 1e-12 * max(1.0, hi):
                    break
            return 0.5 * (lo + hi)
        previous_sigma = float(sigma)
        previous_value = value

    return None
