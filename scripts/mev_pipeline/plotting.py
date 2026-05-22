"""
Shared data-loading and shaping helpers for empirical plotting scripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .theory import backrun_sigma_min, mixed_theta_self, sandwich_sigma_min
from .validation import SchemaError, require_columns


def load_csv(path: str, *, strict: bool) -> pd.DataFrame:
    """
    Load a CSV file with either strict or forgiving behavior.

    Parameters
    ----------
    path:
        CSV path.
    strict:
        When `True`, missing files raise `FileNotFoundError`; otherwise an empty
        dataframe is returned with a warning printed by the caller.

    Returns
    -------
    pandas.DataFrame
        Loaded dataframe, or an empty dataframe for non-strict missing inputs.

    Notes
    -----
    Plotting scripts sometimes treat one dataset as optional, so both modes are
    useful.

    Examples
    --------
    >>> load_csv('/tmp/does-not-exist.csv', strict=False).empty
    True
    """
    csv_path = Path(path)
    if not csv_path.exists():
        if strict:
            raise FileNotFoundError(f"File not found: {path}")
        return pd.DataFrame()
    return pd.read_csv(csv_path, low_memory=False)


def sigma_series(series: pd.Series, *, use_abs: bool) -> pd.Series:
    """
    Normalize a sigma series for plotting.

    Parameters
    ----------
    series:
        Sigma-like numeric series.
    use_abs:
        Whether to plot `|sigma|` instead of signed sigma.

    Returns
    -------
    pandas.Series
        Numeric sigma series.

    Notes
    -----
    Non-numeric values are coerced to `NaN`.

    Examples
    --------
    >>> sigma_series(pd.Series([-1, 2]), use_abs=True).tolist()
    [1, 2]
    """
    sigma = pd.to_numeric(series, errors="coerce")
    return sigma.abs() if use_abs else sigma


def filter_self_funded_sandwiches(df_sand: pd.DataFrame) -> pd.DataFrame:
    """
    Keep classical sandwich rows whose front/back borrowed-token amounts match.

    Parameters
    ----------
    df_sand:
        Sandwich tidy dataframe. If a `pattern_type` column is present, only
        `Classical` rows are considered; otherwise the input is assumed to be an
        already-classical subset.

    Returns
    -------
    pandas.DataFrame
        Copy of the self-funded classical subset.

    Notes
    -----
    Direction matters: for `swap_x2y`, the borrowed token is token1; for
    `swap_y2x`, the borrowed token is token0. Amount columns are gross pool
    deltas and are compared directly in human token units.

    Examples
    --------
    >>> df = pd.DataFrame({
    ...     'pattern_type': ['Classical', 'JIT-Sandwich'],
    ...     'front_dir': ['swap_x2y', 'swap_x2y'],
    ...     'front_a0': [1, 1], 'back_a0': [2, 2],
    ...     'front_a1': [3, 3], 'back_a1': [3, 3],
    ... })
    >>> len(filter_self_funded_sandwiches(df))
    1
    """
    required = ["front_a0", "front_a1", "back_a0", "back_a1", "front_dir"]
    require_columns(df_sand, required, dataset_name="Sandwich tidy output")

    if "pattern_type" in df_sand.columns:
        subset = df_sand[
            df_sand["pattern_type"].astype(str).str.strip().str.lower().eq("classical")
        ].copy()
    else:
        subset = df_sand.copy()
    if subset.empty:
        return subset

    dec0 = subset.get("token0_decimals")
    if dec0 is None:
        dec0 = subset.get("dec0")
    if dec0 is None:
        dec0 = pd.Series(6, index=subset.index)
    dec0 = dec0.astype(int)

    dec1 = subset.get("token1_decimals")
    if dec1 is None:
        dec1 = subset.get("dec1")
    if dec1 is None:
        dec1 = pd.Series(18, index=subset.index)
    dec1 = dec1.astype(int)

    fa0 = pd.to_numeric(subset["front_a0"], errors="coerce").abs().to_numpy()
    ba0 = pd.to_numeric(subset["back_a0"], errors="coerce").abs().to_numpy()
    fa1 = pd.to_numeric(subset["front_a1"], errors="coerce").abs().to_numpy()
    ba1 = pd.to_numeric(subset["back_a1"], errors="coerce").abs().to_numpy()

    front_dir = subset["front_dir"].astype(str).to_numpy()
    is_x2y = front_dir == "swap_x2y"

    diff_token1 = (ba1 / (10.0 ** dec1)) - (fa1 / (10.0 ** dec1))
    diff_token0 = (ba0 / (10.0 ** dec0)) - (fa0 / (10.0 ** dec0))
    diff_tokens = np.where(is_x2y, diff_token1, diff_token0)

    rtol = 2e-6
    atol_token1 = 5.0 * (10.0 ** (-dec1))
    atol_token0 = 5.0 * (10.0 ** (-dec0))
    atol = np.where(is_x2y, atol_token1, atol_token0)

    is_self_funded = np.isclose(diff_tokens, 0.0, rtol=rtol, atol=atol)
    return subset.loc[is_self_funded].copy()


def prepare_jit_frame(df_jit: pd.DataFrame, *, use_abs_sigma: bool, include_origin: bool) -> pd.DataFrame:
    """
    Prepare tidy JIT rows for plotting.

    Parameters
    ----------
    df_jit:
        JIT tidy dataframe.
    use_abs_sigma:
        Whether to plot absolute sigma.
    include_origin:
        Whether to include the `origin` column in the returned frame.

    Returns
    -------
    pandas.DataFrame
        Plot-ready dataframe with shared column names.

    Notes
    -----
    The returned columns are aligned with the empirical plotting scripts to keep
    the visualization layer thin.

    Examples
    --------
    >>> prepare_jit_frame(pd.DataFrame({'sigma_gross':[1.0], 'profit_total_per_x0':[2.0]}), use_abs_sigma=True, include_origin=False).shape[0]
    1
    """
    if df_jit.empty:
        return pd.DataFrame()
    require_columns(df_jit, ["sigma_gross", "profit_total_per_x0"], dataset_name="JIT tidy output")
    out = pd.DataFrame(
        {
            "sigma": sigma_series(df_jit["sigma_gross"], use_abs=use_abs_sigma),
            "profit": pd.to_numeric(df_jit["profit_total_per_x0"], errors="coerce"),
            "label": "JIT",
            "under_threshold": False,
            "threshold_reason": "not applicable",
        }
    )
    if include_origin:
        out["origin"] = df_jit["origin"].astype(str) if "origin" in df_jit.columns else "(unknown)"
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def prepare_sandwich_frame(
    df_sand: pd.DataFrame,
    *,
    kind: str,
    label: str,
    use_abs_sigma: bool,
    include_origin: bool,
    include_threshold: bool,
) -> pd.DataFrame:
    """
    Prepare tidy sandwich rows for plotting.

    Parameters
    ----------
    df_sand:
        Sandwich tidy dataframe.
    kind:
        Lower-case pattern selector (`classical` or `jit-sandwich`).
    label:
        Display label used in plots.
    use_abs_sigma:
        Whether to plot absolute sigma.
    include_origin:
        Whether to include the `origin` column in the returned frame.
    include_threshold:
        Whether to compute the `under_threshold` flag using the strategy-specific
        condition from the paper.

    Returns
    -------
    pandas.DataFrame
        Plot-ready dataframe with shared column names.

    Notes
    -----
    The input dataframe is filtered on `pattern_type` before any required-column
    checks so empty subsets can return cleanly.

    Examples
    --------
    >>> prepare_sandwich_frame(pd.DataFrame({'pattern_type':['Classical'], 'sigma_gross':[1.0], 'profit_per_x0':[2.0], 'eps_gross':[0.1], 'r':[0.9995]}), kind='classical', label='Classical sandwich', use_abs_sigma=True, include_origin=False, include_threshold=True).shape[0]
    1
    """
    if df_sand.empty:
        return pd.DataFrame()
    require_columns(df_sand, ["pattern_type"], dataset_name="Sandwich tidy output")
    subset = df_sand[df_sand["pattern_type"].astype(str).str.strip().str.lower() == kind]
    if subset.empty:
        return pd.DataFrame()

    required = ["sigma_gross", "profit_per_x0"]
    if include_threshold:
        required.extend(["eps_gross", "r"])
        if kind == "jit-sandwich" and "alpha" not in subset.columns:
            required.append("attacker_liq_share")
    require_columns(subset, required, dataset_name=f"Sandwich tidy output ({label})")

    sigma_raw = pd.to_numeric(subset["sigma_gross"], errors="coerce")
    sigma_abs = sigma_raw.abs()
    out = pd.DataFrame(
        {
            "sigma": sigma_abs if use_abs_sigma else sigma_raw,
            "profit": pd.to_numeric(subset["profit_per_x0"], errors="coerce"),
            "label": label,
            "under_threshold": False,
            "threshold_reason": "not checked",
        }
    )
    if include_threshold:
        eps_abs = pd.to_numeric(subset["eps_gross"], errors="coerce").abs()
        r_values = pd.to_numeric(subset["r"], errors="coerce")

        if kind == "classical":
            sigma_min = pd.Series(
                [sandwich_sigma_min(float(eps), float(r)) for eps, r in zip(eps_abs, r_values)],
                index=subset.index,
            )
            under = sigma_abs <= sigma_min
            under = under.where(np.isfinite(sigma_min), True)
            out["under_threshold"] = under.astype(bool)
            out["threshold_reason"] = np.where(
                out["under_threshold"],
                "sigma <= sigma_min_sandwich(epsilon)",
                "sigma > sigma_min_sandwich(epsilon)",
            )
        elif kind == "jit-sandwich":
            if "alpha" in subset.columns:
                alpha = pd.to_numeric(subset["alpha"], errors="coerce")
            else:
                share = pd.to_numeric(subset["attacker_liq_share"], errors="coerce")
                share = share.clip(lower=0.0, upper=1.0 - 1e-12)
                alpha = share / (1.0 - share)

            theta_self = pd.Series(
                [
                    mixed_theta_self(float(eps), float(a), float(sigma), float(r))
                    for eps, a, sigma, r in zip(eps_abs, alpha, sigma_abs, r_values)
                ],
                index=subset.index,
            )
            out["under_threshold"] = (~np.isfinite(theta_self) | (theta_self <= 0.0)).astype(bool)
            out["threshold_reason"] = np.where(
                out["under_threshold"],
                "theta_self <= 0",
                "theta_self > 0",
            )
        else:
            raise SchemaError(f"Unsupported sandwich kind for threshold checks: {kind!r}")
    if include_origin:
        out["origin"] = subset["origin"].astype(str) if "origin" in subset.columns else "(unknown)"
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def prepare_backrun_frame(
    df_backrun: pd.DataFrame,
    *,
    use_abs_sigma: bool,
    include_origin: bool,
    include_threshold: bool,
) -> pd.DataFrame:
    """
    Prepare tidy reverse back-run rows for plotting.

    Parameters
    ----------
    df_backrun:
        Reverse back-run tidy dataframe.
    use_abs_sigma:
        Whether to plot absolute sigma.
    include_origin:
        Whether to include the arbitrage origin column in the returned frame.
    include_threshold:
        Whether to derive `under_threshold` from the corrected back-run
        profitability threshold.

    Returns
    -------
    pandas.DataFrame
        Plot-ready dataframe with shared column names.

    Notes
    -----
    Reverse back-run plots use the observed profit column `profit_obs_per_x0`.
    When a `reverse_label` column is present, only rows labeled `candidate` are
    plotted so the realized-profit displays match the Section 3 profit-analysis
    sample.  When the dataframe has `r`, the threshold is recomputed as
    `sigma <= (1/sqrt(r)-1)/r`; otherwise the legacy `viable_sigma` flag is
    used as a fallback.

    Examples
    --------
    >>> prepare_backrun_frame(pd.DataFrame({'sigma_gross':[1.0], 'profit_obs_per_x0':[2.0], 'arb_origin':['0xabc'], 'viable_sigma':[True]}), use_abs_sigma=True, include_origin=True, include_threshold=True).shape[0]
    1
    """
    if df_backrun.empty:
        return pd.DataFrame()
    if "reverse_label" in df_backrun.columns:
        df_backrun = df_backrun.loc[df_backrun["reverse_label"].astype(str).eq("candidate")].copy()
        if df_backrun.empty:
            return pd.DataFrame()

    required = ["sigma_gross", "profit_obs_per_x0"]
    if include_origin:
        required.append("arb_origin")
    if include_threshold and "r" not in df_backrun.columns:
        required.append("viable_sigma")
    require_columns(df_backrun, required, dataset_name="Reverse back-run tidy output")

    out = pd.DataFrame(
        {
            "sigma": sigma_series(df_backrun["sigma_gross"], use_abs=use_abs_sigma),
            "profit": pd.to_numeric(df_backrun["profit_obs_per_x0"], errors="coerce"),
            "label": "Back-run candidates",
            "under_threshold": False,
            "threshold_reason": "not checked",
        }
    )
    if include_origin:
        out["origin"] = df_backrun["arb_origin"].astype(str)
    if include_threshold:
        sigma_abs = sigma_series(df_backrun["sigma_gross"], use_abs=True)
        if "r" in df_backrun.columns:
            r_values = pd.to_numeric(df_backrun["r"], errors="coerce")
            sigma_min = pd.Series(
                [backrun_sigma_min(float(r)) if np.isfinite(r) and r > 0.0 else np.nan for r in r_values],
                index=df_backrun.index,
            )
            under = sigma_abs <= sigma_min
            under = under.where(np.isfinite(sigma_min), True)
            out["under_threshold"] = under.astype(bool)
        else:
            out["under_threshold"] = ~pd.to_numeric(df_backrun["viable_sigma"], errors="coerce").astype(bool)
        out["threshold_reason"] = np.where(
            out["under_threshold"],
            "sigma <= sigma_min_backrun",
            "sigma > sigma_min_backrun",
        )
    return out.replace([np.inf, -np.inf], np.nan).dropna()
