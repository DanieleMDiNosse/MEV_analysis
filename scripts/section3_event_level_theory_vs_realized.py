#!/usr/bin/env python3
"""
Build event-level gross theory-vs-realized diagnostics for Section 3.

This script compares gross on-chain AMM profit with the corresponding
single-tick theory value evaluated at each event's observed parameters.  It
does not include gas, bribes, or paper-level optimized curve outputs.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR, discover_tidy_path
from mev_pipeline.theory import (
    backrun_opt_profit_base,
    jit_profit_normalized,
    mixed_profit_normalized,
    mixed_theta_self,
    sandwich_profit_normalized,
)


REVERSE_BACKRUN_PROFIT_LABEL = "candidate"

OUTPUT_COLUMNS = [
    "bundle_key",
    "source_file",
    "source_row",
    "strategy",
    "sample",
    "model_variant",
    "block_number",
    "searcher",
    "front_tx",
    "mint_tx",
    "burn_tx",
    "back_tx",
    "victim_tx",
    "victim_txs",
    "victim_dir",
    "sigma_gross",
    "eps_gross",
    "attacker_liq_share",
    "alpha",
    "r",
    "x0",
    "y0",
    "realized_profit_token0",
    "realized_profit_per_x0",
    "theory_profit_token0",
    "theory_profit_per_x0",
    "comparable",
    "non_comparable_reason",
    "residual_per_x0",
    "abs_residual_per_x0",
    "same_sign",
    "self_funded_classical",
    "reverse_label",
    "viable_sigma",
    "near_target",
    "input_formula_profit_per_x0",
    "formula_replication_error_per_x0",
]


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Parameters
    ----------
    None

    Returns
    -------
    argparse.Namespace
        Parsed paths and fee-tier options.

    Notes
    -----
    Defaults read the existing tidy Section 3 outputs.  No RPC or slippage
    inputs are used.

    Examples
    --------
    >>> parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        description="Create event-level gross theory-vs-realized diagnostics."
    )
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--in-jit", type=Path, default=None)
    parser.add_argument("--in-sand", type=Path, default=None)
    parser.add_argument("--in-sand-self-funded", type=Path, default=None)
    parser.add_argument("--in-backrun", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_event_level_theory_vs_realized.csv",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], *, label: str) -> None:
    """
    Validate that a dataframe contains required columns.

    Parameters
    ----------
    df:
        Input dataframe to validate.
    columns:
        Required column names.
    label:
        Dataset label used in error messages.

    Returns
    -------
    None
        Raises `ValueError` if columns are missing.

    Notes
    -----
    Explicit validation makes schema drift visible before formulas are applied.

    Examples
    --------
    >>> require_columns(pd.DataFrame({"x": [1]}), ["x"], label="demo")
    """
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def parse_tx_list(value: object) -> list[str]:
    """
    Parse a serialized transaction-hash list.

    Parameters
    ----------
    value:
        A Python-list-like string, a list/tuple, a single hash string, or NaN.

    Returns
    -------
    list[str]
        Lowercase transaction hashes with empty/missing values removed.

    Notes
    -----
    Tidy files store `victim_txs` as serialized Python lists.  Using
    `ast.literal_eval` avoids brittle string splitting.

    Examples
    --------
    >>> parse_tx_list("['0xABC', '']")
    ['0xabc']
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        raw_values = value
    else:
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []
        try:
            parsed = ast.literal_eval(text)
            raw_values = parsed if isinstance(parsed, (list, tuple)) else [parsed]
        except (SyntaxError, ValueError):
            raw_values = [text]
    return [str(item).strip().lower() for item in raw_values if str(item).strip()]


def normalize_hash(value: object) -> str:
    """
    Normalize a transaction hash for keys.

    Parameters
    ----------
    value:
        Hash-like object or missing value.

    Returns
    -------
    str
        Lowercase hash string, or an empty string for missing values.

    Notes
    -----
    This is used only for deterministic keys and subset joins, not for any
    numerical computation.

    Examples
    --------
    >>> normalize_hash("0xABC")
    '0xabc'
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return text.lower()


def canonical_victim_key(value: object) -> str:
    """
    Build a stable victim-list key.

    Parameters
    ----------
    value:
        Serialized victim transaction list.

    Returns
    -------
    str
        Pipe-separated lowercase victim hashes in observed order.

    Notes
    -----
    Victim order is retained because the detected bundle is an ordered sequence.

    Examples
    --------
    >>> canonical_victim_key("['0xa', '0xb']")
    '0xa|0xb'
    """
    return "|".join(parse_tx_list(value))


def alpha_from_liquidity_share(share: pd.Series) -> pd.Series:
    """
    Convert observed LP share into the paper's alpha.

    Parameters
    ----------
    share:
        Series of attacker LP shares.

    Returns
    -------
    pandas.Series
        `alpha = share / (1 - share)` for valid `0 < share < 1`, otherwise NaN.

    Notes
    -----
    This prevents the common mistake of treating LP share itself as alpha.

    Examples
    --------
    >>> alpha_from_liquidity_share(pd.Series([0.5])).iloc[0]
    1.0
    """
    numeric_share = pd.to_numeric(share, errors="coerce")
    valid = numeric_share.gt(0.0) & numeric_share.lt(1.0) & np.isfinite(numeric_share)
    alpha = pd.Series(np.nan, index=share.index, dtype=float)
    alpha.loc[valid] = numeric_share.loc[valid] / (1.0 - numeric_share.loc[valid])
    return alpha


def sandwich_bundle_key(row: pd.Series) -> str:
    """
    Build a stable key for a sandwich-family event.

    Parameters
    ----------
    row:
        Sandwich dataframe row.

    Returns
    -------
    str
        Deterministic event key.

    Notes
    -----
    The key includes transaction anchors and the victim list so the self-funded
    subset can be tagged without duplicating event rows.

    Examples
    --------
    >>> sandwich_bundle_key(pd.Series({"pattern_type": "Classical", "block_number": 1, "front_tx": "0xf", "mint_tx": None, "burn_tx": None, "back_tx": "0xb", "victim_txs": "['0xv']"}))
    'sandwich:Classical:1:0xf:::0xb:0xv'
    """
    parts = [
        "sandwich",
        str(row.get("pattern_type", "")),
        str(int(row.get("block_number"))) if pd.notna(row.get("block_number")) else "",
        normalize_hash(row.get("front_tx")),
        normalize_hash(row.get("mint_tx")),
        normalize_hash(row.get("burn_tx")),
        normalize_hash(row.get("back_tx")),
        canonical_victim_key(row.get("victim_txs")),
    ]
    return ":".join(parts)


def jit_bundle_key(row: pd.Series) -> str:
    """
    Build a stable key for a pure JIT event.

    Parameters
    ----------
    row:
        JIT dataframe row.

    Returns
    -------
    str
        Deterministic event key.

    Notes
    -----
    The key mirrors the transaction anchors needed by tick diagnostics.

    Examples
    --------
    >>> jit_bundle_key(pd.Series({"block_number": 1, "mint_tx": "0xm", "burn_tx": "0xb", "victim_txs": "['0xv']"}))
    'jit:1:0xm:0xb:0xv'
    """
    parts = [
        "jit",
        str(int(row.get("block_number"))) if pd.notna(row.get("block_number")) else "",
        normalize_hash(row.get("mint_tx")),
        normalize_hash(row.get("burn_tx")),
        canonical_victim_key(row.get("victim_txs")),
    ]
    return ":".join(parts)


def reverse_bundle_key(row: pd.Series) -> str:
    """
    Build a stable key for a reverse back-run event.

    Parameters
    ----------
    row:
        Reverse back-run dataframe row.

    Returns
    -------
    str
        Deterministic event key.

    Notes
    -----
    Reverse back-runs have a single victim transaction and one controlled
    back-run transaction.

    Examples
    --------
    >>> reverse_bundle_key(pd.Series({"block_number": 1, "victim_tx": "0xv", "back_tx": "0xb"}))
    'reverse:1:0xv:0xb'
    """
    parts = [
        "reverse",
        str(int(row.get("block_number"))) if pd.notna(row.get("block_number")) else "",
        normalize_hash(row.get("victim_tx")),
        normalize_hash(row.get("back_tx")),
    ]
    return ":".join(parts)


def build_self_funded_key_set(self_funded: pd.DataFrame) -> set[str]:
    """
    Build keys for the classical self-funded sandwich subset.

    Parameters
    ----------
    self_funded:
        Tidy self-funded sandwich dataframe.

    Returns
    -------
    set[str]
        Event keys identifying self-funded classical sandwiches.

    Notes
    -----
    The subset is used only as a flag.  It must not be appended to the full
    sandwich sample because that would duplicate events.

    Examples
    --------
    >>> build_self_funded_key_set(pd.DataFrame()).__class__ is set
    True
    """
    if self_funded.empty:
        return set()
    require_columns(
        self_funded,
        ["pattern_type", "block_number", "front_tx", "back_tx", "victim_txs"],
        label="self-funded sandwich",
    )
    classical = self_funded.loc[self_funded["pattern_type"].eq("Classical")]
    return {sandwich_bundle_key(row) for _, row in classical.iterrows()}


def count_matching_self_funded_classical(sandwich: pd.DataFrame, self_funded_keys: set[str]) -> int:
    """
    Count self-funded classical keys that exist in the current sandwich sample.

    Parameters
    ----------
    sandwich:
        Full tidy sandwich dataframe.
    self_funded_keys:
        Keys built from the self-funded subset file.

    Returns
    -------
    int
        Number of current classical sandwich rows flagged as self-funded.

    Notes
    -----
    Self-funded subset files can be stale relative to a regenerated full
    sandwich file.  Validation should expect the intersection with the current
    full sample, not every key in the subset file.

    Examples
    --------
    >>> count_matching_self_funded_classical(pd.DataFrame(), set())
    0
    """
    if sandwich.empty or not self_funded_keys:
        return 0
    require_columns(
        sandwich,
        ["pattern_type", "block_number", "front_tx", "back_tx", "victim_txs"],
        label="sandwich self-funded intersection",
    )
    classical = sandwich.loc[sandwich["pattern_type"].eq("Classical")]
    return sum(sandwich_bundle_key(row) in self_funded_keys for _, row in classical.iterrows())


def build_jit_rows(jit: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    """
    Build event-level rows for pure JIT.

    Parameters
    ----------
    jit:
        JIT tidy dataframe.
    source_file:
        Source CSV path.

    Returns
    -------
    pandas.DataFrame
        Gross theory-vs-realized rows for pure JIT events.

    Notes
    -----
    Theory uses observed alpha and observed victim size; no gas or optimized
    alpha ceiling enters this calculation.

    Examples
    --------
    >>> build_jit_rows(pd.DataFrame(), Path("jit.csv"))  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "origin",
        "mint_tx",
        "burn_tx",
        "victim_txs",
        "attacker_liq_share",
        "sigma_gross",
        "r",
        "x0",
        "y0",
        "profit_total_token0",
        "profit_total_per_x0",
        "victim_dir",
    ]
    require_columns(jit, required, label=str(source_file))
    work = jit.loc[jit["pattern_type"].eq("Pure JIT")].copy()
    work["source_row"] = work.index.astype(int)
    work["alpha"] = alpha_from_liquidity_share(work["attacker_liq_share"])
    theory_per_x0 = [
        jit_profit_normalized(alpha, sigma, r)
        for alpha, sigma, r in zip(work["alpha"], work["sigma_gross"], work["r"])
    ]
    work["theory_profit_per_x0"] = theory_per_x0
    work["theory_profit_token0"] = work["theory_profit_per_x0"] * work["x0"]
    work["comparable"] = np.isfinite(work["theory_profit_per_x0"])
    work["non_comparable_reason"] = np.where(work["comparable"], "", "invalid_alpha_or_sigma")
    work["bundle_key"] = [jit_bundle_key(row) for _, row in work.iterrows()]

    out = pd.DataFrame(
        {
            "bundle_key": work["bundle_key"],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": "Pure JIT",
            "sample": "full",
            "model_variant": "fixed_observed_alpha",
            "block_number": work["block_number"],
            "searcher": work["origin"],
            "front_tx": pd.NA,
            "mint_tx": work["mint_tx"],
            "burn_tx": work["burn_tx"],
            "back_tx": pd.NA,
            "victim_tx": pd.NA,
            "victim_txs": work["victim_txs"],
            "victim_dir": work["victim_dir"],
            "sigma_gross": work["sigma_gross"],
            "eps_gross": np.nan,
            "attacker_liq_share": work["attacker_liq_share"],
            "alpha": work["alpha"],
            "r": work["r"],
            "x0": work["x0"],
            "y0": work["y0"],
            "realized_profit_token0": work["profit_total_token0"],
            "realized_profit_per_x0": work["profit_total_per_x0"],
            "theory_profit_token0": work["theory_profit_token0"],
            "theory_profit_per_x0": work["theory_profit_per_x0"],
            "comparable": work["comparable"],
            "non_comparable_reason": work["non_comparable_reason"],
            "self_funded_classical": False,
            "reverse_label": pd.NA,
            "viable_sigma": pd.NA,
            "near_target": pd.NA,
            "input_formula_profit_per_x0": np.nan,
            "formula_replication_error_per_x0": np.nan,
        }
    )
    return finalize_residual_columns(out)


def build_sandwich_rows(
    sandwich: pd.DataFrame,
    source_file: Path,
    *,
    self_funded_keys: set[str],
) -> pd.DataFrame:
    """
    Build event-level rows for classical and JIT-sandwich events.

    Parameters
    ----------
    sandwich:
        Full sandwich tidy dataframe.
    source_file:
        Source CSV path.
    self_funded_keys:
        Event keys identifying the self-funded classical subset.

    Returns
    -------
    pandas.DataFrame
        Gross theory-vs-realized rows for classical and mixed JIT-sandwich
        events.

    Notes
    -----
    Classical theory uses observed `eps_gross`.  JIT-sandwich theory uses
    observed `eps_gross` and alpha, but rows with non-positive mixed
    `theta_self` are marked non-comparable instead of forced to zero.

    Examples
    --------
    >>> build_sandwich_rows(pd.DataFrame(), Path("sand.csv"), self_funded_keys=set())  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "origin",
        "front_tx",
        "back_tx",
        "victim_txs",
        "mint_tx",
        "burn_tx",
        "attacker_liq_share",
        "eps_gross",
        "sigma_gross",
        "r",
        "x0",
        "y0",
        "profit_token0",
        "profit_per_x0",
        "sand_pi_obs_per_x0",
        "victim_dir",
    ]
    require_columns(sandwich, required, label=str(source_file))
    work = sandwich.loc[sandwich["pattern_type"].isin(["Classical", "JIT-Sandwich"])].copy()
    work["source_row"] = work.index.astype(int)
    work["bundle_key"] = [sandwich_bundle_key(row) for _, row in work.iterrows()]
    work["alpha"] = alpha_from_liquidity_share(work["attacker_liq_share"])

    is_classical = work["pattern_type"].eq("Classical")
    theory_per_x0 = np.full(len(work), np.nan, dtype=float)
    theta_self = np.full(len(work), np.nan, dtype=float)

    classical_idx = np.flatnonzero(is_classical.to_numpy())
    for pos in classical_idx:
        row = work.iloc[pos]
        theory_per_x0[pos] = sandwich_profit_normalized(
            float(row["eps_gross"]), float(row["sigma_gross"]), float(row["r"])
        )

    mixed_idx = np.flatnonzero((~is_classical).to_numpy())
    for pos in mixed_idx:
        row = work.iloc[pos]
        theta = mixed_theta_self(
            float(row["eps_gross"]),
            float(row["alpha"]),
            float(row["sigma_gross"]),
            float(row["r"]),
        )
        theta_self[pos] = theta
        if np.isfinite(theta) and theta > 0.0:
            theory_per_x0[pos] = mixed_profit_normalized(
                float(row["eps_gross"]),
                float(row["alpha"]),
                float(row["sigma_gross"]),
                float(row["r"]),
            )

    work["theta_self"] = theta_self
    work["theory_profit_per_x0"] = theory_per_x0
    work["theory_profit_token0"] = work["theory_profit_per_x0"] * work["x0"]
    work["comparable"] = np.isfinite(work["theory_profit_per_x0"])
    work["non_comparable_reason"] = ""
    work.loc[is_classical & ~work["comparable"], "non_comparable_reason"] = "invalid_eps_or_sigma"
    work.loc[
        ~is_classical & ~work["comparable"] & ~np.isfinite(work["alpha"]),
        "non_comparable_reason",
    ] = "invalid_alpha"
    work.loc[
        ~is_classical
        & ~work["comparable"]
        & np.isfinite(work["alpha"])
        & (~np.isfinite(work["theta_self"]) | (work["theta_self"] <= 0.0)),
        "non_comparable_reason",
    ] = "mixed_theta_self_nonpositive"

    out = pd.DataFrame(
        {
            "bundle_key": work["bundle_key"],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": work["pattern_type"],
            "sample": "full",
            "model_variant": np.where(is_classical, "fixed_observed_epsilon", "fixed_observed_epsilon_alpha"),
            "block_number": work["block_number"],
            "searcher": work["origin"],
            "front_tx": work["front_tx"],
            "mint_tx": work["mint_tx"],
            "burn_tx": work["burn_tx"],
            "back_tx": work["back_tx"],
            "victim_tx": pd.NA,
            "victim_txs": work["victim_txs"],
            "victim_dir": work["victim_dir"],
            "sigma_gross": work["sigma_gross"],
            "eps_gross": work["eps_gross"],
            "attacker_liq_share": work["attacker_liq_share"],
            "alpha": work["alpha"],
            "r": work["r"],
            "x0": work["x0"],
            "y0": work["y0"],
            "realized_profit_token0": work["profit_token0"],
            "realized_profit_per_x0": work["profit_per_x0"],
            "theory_profit_token0": work["theory_profit_token0"],
            "theory_profit_per_x0": work["theory_profit_per_x0"],
            "comparable": work["comparable"],
            "non_comparable_reason": work["non_comparable_reason"],
            "self_funded_classical": [
                key in self_funded_keys if classical else False
                for key, classical in zip(work["bundle_key"], is_classical)
            ],
            "reverse_label": pd.NA,
            "viable_sigma": pd.NA,
            "near_target": pd.NA,
            "input_formula_profit_per_x0": np.where(is_classical, work["sand_pi_obs_per_x0"], np.nan),
            "formula_replication_error_per_x0": np.where(
                is_classical,
                work["theory_profit_per_x0"] - work["sand_pi_obs_per_x0"],
                np.nan,
            ),
        }
    )
    return finalize_residual_columns(out)


def filter_reverse_backrun_profit_sample(reverse: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the reverse back-run rows used in profit-analysis diagnostics.

    Parameters
    ----------
    reverse:
        Reverse back-run tidy dataframe containing `reverse_label`.

    Returns
    -------
    pandas.DataFrame
        Copy restricted to rows labeled as candidate reverse back-runs.

    Notes
    -----
    The raw reverse detector intentionally over-collects adjacent opposite-side
    swaps.  Section 3 profit diagnostics use only `reverse_label == "candidate"`.
    In current tidy files, that label is reserved for high-confidence atomic
    reverse back-runs: viable victim displacement, correct reverse-leg direction,
    target improvement, near-target execution, and positive observed gross
    profit.  Subthreshold, no-reversion, off-target, and unprofitable rows are
    treated as heuristic noise for this comparison.

    Examples
    --------
    >>> filter_reverse_backrun_profit_sample(pd.DataFrame({"reverse_label": ["candidate", "subthreshold"]})).shape[0]
    1
    """
    require_columns(reverse, ["reverse_label"], label="reverse back-run profit sample")
    return reverse.loc[reverse["reverse_label"].astype(str).eq(REVERSE_BACKRUN_PROFIT_LABEL)].copy()


def build_reverse_backrun_rows(reverse: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    """
    Build event-level rows for reverse back-runs.

    Parameters
    ----------
    reverse:
        Reverse back-run tidy dataframe.
    source_file:
        Source CSV path.

    Returns
    -------
    pandas.DataFrame
        Gross theory-vs-realized rows for reverse back-runs.

    Notes
    -----
    The theory value is the optimal back-run value at the observed victim size.
    The raw detector over-collects adjacent opposite-side swaps, so this profit
    analysis keeps only rows labeled `candidate`; subthreshold and failed-
    reversion rows remain available in the tidy input as detection diagnostics
    but are not pooled into the realized-profit comparison.

    Examples
    --------
    >>> build_reverse_backrun_rows(pd.DataFrame(), Path("reverse.csv"))  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "arb_origin",
        "victim_tx",
        "back_tx",
        "victim_dir",
        "sigma_gross",
        "r",
        "x0",
        "y0",
        "profit_obs_token0",
        "profit_obs_per_x0",
        "br_pi_star_per_x0",
        "viable_sigma",
        "near_target",
        "reverse_label",
    ]
    require_columns(reverse, required, label=str(source_file))
    work = filter_reverse_backrun_profit_sample(reverse)
    work["source_row"] = work.index.astype(int)
    work["bundle_key"] = [reverse_bundle_key(row) for _, row in work.iterrows()]

    p0 = pd.to_numeric(work["y0"], errors="coerce") / pd.to_numeric(work["x0"], errors="coerce")
    dir_x2y = work["victim_dir"].astype(str).eq("x2y")
    base_reserve = np.where(dir_x2y, work["x0"].astype(float), work["y0"].astype(float))
    native_profit = [
        backrun_opt_profit_base(base, r, sigma)
        for base, r, sigma in zip(base_reserve, work["r"], work["sigma_gross"])
    ]
    theory_token0 = np.where(dir_x2y, native_profit, np.asarray(native_profit, dtype=float) / p0)
    theory_per_x0 = theory_token0 / work["x0"].astype(float)

    work["theory_profit_token0"] = theory_token0
    work["theory_profit_per_x0"] = theory_per_x0
    work["comparable"] = np.isfinite(work["theory_profit_per_x0"])
    work["non_comparable_reason"] = np.where(work["comparable"], "", "invalid_backrun_inputs")

    out = pd.DataFrame(
        {
            "bundle_key": work["bundle_key"],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": "ReverseBackrun",
            "sample": "full",
            "model_variant": "optimal_backrun_given_sigma",
            "block_number": work["block_number"],
            "searcher": work["arb_origin"],
            "front_tx": pd.NA,
            "mint_tx": pd.NA,
            "burn_tx": pd.NA,
            "back_tx": work["back_tx"],
            "victim_tx": work["victim_tx"],
            "victim_txs": work["victim_tx"],
            "victim_dir": work["victim_dir"],
            "sigma_gross": work["sigma_gross"],
            "eps_gross": np.nan,
            "attacker_liq_share": np.nan,
            "alpha": np.nan,
            "r": work["r"],
            "x0": work["x0"],
            "y0": work["y0"],
            "realized_profit_token0": work["profit_obs_token0"],
            "realized_profit_per_x0": work["profit_obs_per_x0"],
            "theory_profit_token0": work["theory_profit_token0"],
            "theory_profit_per_x0": work["theory_profit_per_x0"],
            "comparable": work["comparable"],
            "non_comparable_reason": work["non_comparable_reason"],
            "self_funded_classical": False,
            "reverse_label": work["reverse_label"],
            "viable_sigma": work["viable_sigma"],
            "near_target": work["near_target"],
            "input_formula_profit_per_x0": work["br_pi_star_per_x0"],
            "formula_replication_error_per_x0": work["theory_profit_per_x0"] - work["br_pi_star_per_x0"],
        }
    )
    return finalize_residual_columns(out)


def finalize_residual_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add residual and sign diagnostics to event-level rows.

    Parameters
    ----------
    df:
        Strategy-specific event-level dataframe with realized/theory columns.

    Returns
    -------
    pandas.DataFrame
        Dataframe with residual columns and canonical output ordering.

    Notes
    -----
    Residuals are `realized - theory` and remain NaN for non-comparable rows.

    Examples
    --------
    >>> frame = pd.DataFrame({"realized_profit_per_x0": [2.0], "theory_profit_per_x0": [1.0], "comparable": [True]})
    >>> finalize_residual_columns(frame)["residual_per_x0"].iloc[0]
    1.0
    """
    realized = pd.to_numeric(df["realized_profit_per_x0"], errors="coerce")
    theory = pd.to_numeric(df["theory_profit_per_x0"], errors="coerce")
    comparable = df["comparable"].astype(bool)
    df["residual_per_x0"] = np.where(comparable, realized - theory, np.nan)
    df["abs_residual_per_x0"] = np.where(comparable, np.abs(df["residual_per_x0"]), np.nan)
    same_sign = np.sign(realized) == np.sign(theory)
    df["same_sign"] = np.where(comparable & np.isfinite(realized) & np.isfinite(theory), same_sign, False)
    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df[OUTPUT_COLUMNS].copy()


def validate_event_level_output(
    df: pd.DataFrame,
    *,
    expected_counts: dict[str, int],
    expected_self_funded_classical: int,
) -> None:
    """
    Validate the event-level theory-vs-realized output.

    Parameters
    ----------
    df:
        Combined event-level dataframe.
    expected_counts:
        Expected row counts by strategy based on the source inputs.
    expected_self_funded_classical:
        Number of self-funded classical rows expected from the subset file.

    Returns
    -------
    None
        Raises `ValueError` if validation fails.

    Notes
    -----
    These checks intentionally prevent gas/bribe/slippage fields from entering
    this gross AMM comparison.

    Examples
    --------
    >>> validate_event_level_output(pd.DataFrame(), expected_counts={}, expected_self_funded_classical=0)  # doctest: +SKIP
    """
    require_columns(df, OUTPUT_COLUMNS, label="event-level output")

    forbidden_terms = ("gas", "bribe", "slippage", "net_profit")
    forbidden_columns = [
        column for column in df.columns if any(term in column.lower() for term in forbidden_terms)
    ]
    if forbidden_columns:
        raise ValueError(
            "Gross theory-vs-realized output contains forbidden columns: "
            + ", ".join(forbidden_columns)
        )

    observed_counts = df["strategy"].value_counts().to_dict()
    if observed_counts != expected_counts:
        raise ValueError(
            f"Unexpected strategy counts. Observed {observed_counts}, expected {expected_counts}."
        )

    if df["bundle_key"].duplicated().any():
        duplicates = df.loc[df["bundle_key"].duplicated(), "bundle_key"].head().tolist()
        raise ValueError(f"Duplicate bundle keys in event-level output: {duplicates}")

    numeric_required = [
        "r",
        "x0",
        "y0",
        "realized_profit_token0",
        "realized_profit_per_x0",
    ]
    for column in numeric_required:
        values = pd.to_numeric(df[column], errors="coerce")
        if not np.isfinite(values).all():
            raise ValueError(f"Column {column} must be finite for every row.")

    comparable = df["comparable"].astype(bool)
    sigma = pd.to_numeric(df["sigma_gross"], errors="coerce")
    if not np.isfinite(sigma.loc[comparable]).all():
        raise ValueError("Comparable rows must have finite sigma_gross.")

    theory = pd.to_numeric(df["theory_profit_per_x0"], errors="coerce")
    residual = pd.to_numeric(df["residual_per_x0"], errors="coerce")
    if not np.isfinite(theory.loc[comparable]).all():
        raise ValueError("Comparable rows must have finite theory_profit_per_x0.")
    if not np.isfinite(residual.loc[comparable]).all():
        raise ValueError("Comparable rows must have finite residual_per_x0.")
    if residual.loc[~comparable].notna().any():
        raise ValueError("Non-comparable rows must not have residuals.")

    jit_sand_bad = df.loc[
        df["strategy"].eq("JIT-Sandwich") & ~comparable,
        "non_comparable_reason",
    ]
    if not jit_sand_bad.isin(["mixed_theta_self_nonpositive", "invalid_alpha"]).all():
        raise ValueError("Unexpected JIT-sandwich non-comparable reason.")

    self_funded_count = int(
        df.loc[df["strategy"].eq("Classical"), "self_funded_classical"].astype(bool).sum()
    )
    if self_funded_count != expected_self_funded_classical:
        raise ValueError(
            "Unexpected self-funded classical count. "
            f"Observed {self_funded_count}, expected {expected_self_funded_classical}."
        )

    formula_error = pd.to_numeric(df["formula_replication_error_per_x0"], errors="coerce")
    classical_check_mask = df["strategy"].eq("Classical") & df["input_formula_profit_per_x0"].notna()
    if classical_check_mask.any() and formula_error.loc[classical_check_mask].abs().max() > 1e-10:
        raise ValueError("Classical formula replication error exceeds tolerance.")


def summarize_by_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize event-level diagnostics by strategy.

    Parameters
    ----------
    df:
        Validated event-level output.

    Returns
    -------
    pandas.DataFrame
        Strategy summary with row counts, comparable counts, correlations,
        median absolute residuals, and same-sign rates.

    Notes
    -----
    The summary is printed for validation.  It is not written as a paper table
    by this script.

    Examples
    --------
    >>> summarize_by_strategy(pd.DataFrame())  # doctest: +SKIP
    """
    rows: list[dict[str, object]] = []
    for strategy, group in df.groupby("strategy", sort=True):
        comparable = group.loc[group["comparable"].astype(bool)].copy()
        if len(comparable) >= 2:
            corr = comparable["realized_profit_per_x0"].corr(comparable["theory_profit_per_x0"])
        else:
            corr = np.nan
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "n_comparable": len(comparable),
                "corr_realized_theory": corr,
                "median_abs_residual_per_x0": comparable["abs_residual_per_x0"].median(),
                "same_sign_rate": comparable["same_sign"].mean() if len(comparable) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """
    Run the event-level gross theory-vs-realized build.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes one event-level CSV and prints validation summaries.

    Notes
    -----
    This script is deliberately gross-only.  Gas-only net profit is handled by
    `section3_net_profit_after_gas.py`, and bribes are not estimated in v1.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    """
    args = parse_args()
    jit_path = args.in_jit or discover_tidy_path(MEV_OUT_DIR, "jit_cycles_tidy", fee_value=args.fee_bps)
    sandwich_path = args.in_sand or discover_tidy_path(
        MEV_OUT_DIR, "sandwich_attacks_tidy", fee_value=args.fee_bps
    )
    self_funded_path = args.in_sand_self_funded or discover_tidy_path(
        MEV_OUT_DIR, "sandwich_attacks_tidy_self_funded", fee_value=args.fee_bps
    )
    reverse_path = args.in_backrun or discover_tidy_path(
        MEV_OUT_DIR, "reverse_backruns_tidy", fee_value=args.fee_bps
    )

    jit = pd.read_csv(jit_path)
    sandwich = pd.read_csv(sandwich_path)
    self_funded = pd.read_csv(self_funded_path) if self_funded_path.exists() else pd.DataFrame()
    reverse = pd.read_csv(reverse_path)
    self_funded_keys = build_self_funded_key_set(self_funded)

    output = pd.concat(
        [
            build_jit_rows(jit, jit_path),
            build_sandwich_rows(sandwich, sandwich_path, self_funded_keys=self_funded_keys),
            build_reverse_backrun_rows(reverse, reverse_path),
        ],
        ignore_index=True,
    )

    expected_counts = {
        "Classical": int(sandwich["pattern_type"].eq("Classical").sum()),
        "JIT-Sandwich": int(sandwich["pattern_type"].eq("JIT-Sandwich").sum()),
        "Pure JIT": int(jit["pattern_type"].eq("Pure JIT").sum()),
        "ReverseBackrun": len(filter_reverse_backrun_profit_sample(reverse)),
    }
    expected_self_funded_classical = count_matching_self_funded_classical(sandwich, self_funded_keys)
    validate_event_level_output(
        output,
        expected_counts=expected_counts,
        expected_self_funded_classical=expected_self_funded_classical,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    print(f"Wrote {len(output):,} event-level gross comparison rows to {args.out}")
    print(summarize_by_strategy(output).to_string(index=False))
    if "reverse_label" in output.columns:
        reverse_counts = output.loc[output["strategy"].eq("ReverseBackrun"), "reverse_label"].value_counts()
        print("Reverse labels:")
        print(reverse_counts.to_string())


if __name__ == "__main__":
    main()
