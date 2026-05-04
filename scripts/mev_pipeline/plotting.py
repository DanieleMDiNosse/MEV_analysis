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
    When the dataframe has `r`, the threshold is recomputed as
    `sigma <= (1/sqrt(r)-1)/r`; otherwise the legacy `viable_sigma` flag is
    used as a fallback.

    Examples
    --------
    >>> prepare_backrun_frame(pd.DataFrame({'sigma_gross':[1.0], 'profit_obs_per_x0':[2.0], 'arb_origin':['0xabc'], 'viable_sigma':[True]}), use_abs_sigma=True, include_origin=True, include_threshold=True).shape[0]
    1
    """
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
            "label": "Back-run Arbitrage",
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
