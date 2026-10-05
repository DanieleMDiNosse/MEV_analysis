#!/usr/bin/env python3
"""
Build the observed Section 3 alpha distribution dataset.

The tidy MEV outputs store the attacker's observed LP share.  The paper's
`alpha` is the added-liquidity multiple relative to pre-existing active
liquidity, so this script converts `share` to `alpha = share / (1 - share)`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR, discover_tidy_path


ID_COLUMNS = [
    "block_number",
    "origin",
    "front_tx",
    "mint_tx",
    "burn_tx",
    "back_tx",
    "victim_txs",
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
    Defaults use the repository's canonical `mev_out` directory and fee suffix.
    This script is deterministic and does not require RPC access.

    Examples
    --------
    >>> args = parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        description="Create event-level observed alpha diagnostics for Section 3."
    )
    parser.add_argument(
        "--in-jit",
        type=Path,
        default=None,
        help="Path to jit_cycles_tidy CSV. Defaults to mev_out/jit_cycles_tidy_5.csv.",
    )
    parser.add_argument(
        "--in-sand",
        type=Path,
        default=None,
        help="Path to sandwich_attacks_tidy CSV. Defaults to mev_out/sandwich_attacks_tidy_5.csv.",
    )
    parser.add_argument(
        "--fee-bps",
        type=float,
        default=5.0,
        help="Fee tier used for default tidy-file discovery, in basis points.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_alpha_distribution.csv",
        help="Output event-level CSV path.",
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
        Column names required by the caller.
    label:
        Human-readable dataset label used in the error message.

    Returns
    -------
    None
        Raises `ValueError` if any required columns are missing.

    Notes
    -----
    This catches schema drift early, before rows are filtered or converted.

    Examples
    --------
    >>> require_columns(pd.DataFrame({"x": [1]}), ["x"], label="demo")
    """
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def load_alpha_inputs(jit_path: Path, sandwich_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the JIT and sandwich tidy inputs.

    Parameters
    ----------
    jit_path:
        CSV containing pure JIT cycles.
    sandwich_path:
        CSV containing classical and JIT-sandwich rows.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Loaded `(jit, sandwich)` dataframes.

    Notes
    -----
    Only CSVs with observed `attacker_liq_share` can enter this alpha
    distribution. Classical sandwich rows remain excluded downstream.

    Examples
    --------
    >>> load_alpha_inputs(Path("jit.csv"), Path("sand.csv"))  # doctest: +SKIP
    """
    jit = pd.read_csv(jit_path)
    sandwich = pd.read_csv(sandwich_path)
    require_columns(jit, ["pattern_type", "attacker_liq_share"], label=str(jit_path))
    require_columns(
        sandwich,
        ["pattern_type", "attacker_liq_share"],
        label=str(sandwich_path),
    )
    return jit, sandwich


def alpha_from_liquidity_share(share: pd.Series) -> pd.Series:
    """
    Convert observed LP share into the paper's liquidity multiple.

    Parameters
    ----------
    share:
        Series of attacker LP shares, expected to satisfy `0 < share < 1`.

    Returns
    -------
    pandas.Series
        Series with `alpha = share / (1 - share)` and invalid rows set to NaN.

    Notes
    -----
    Shares at or above one make alpha undefined. Those rows are not repaired
    because a near-one share would heavily amplify numerical noise.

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


def prepare_alpha_rows(
    df: pd.DataFrame,
    *,
    strategy: str,
    source_file: Path,
    pattern_filter: str,
) -> pd.DataFrame:
    """
    Prepare alpha rows for one strategy.

    Parameters
    ----------
    df:
        Input tidy dataframe.
    strategy:
        Output strategy label, e.g. `Pure JIT` or `JIT-Sandwich`.
    source_file:
        Path to the source CSV, stored by filename in the output.
    pattern_filter:
        `pattern_type` value to keep from the input dataframe.

    Returns
    -------
    pandas.DataFrame
        Event-level alpha rows with identifiers, observed share, alpha, log10
        alpha, and threshold indicators.

    Notes
    -----
    Invalid or missing LP-share rows are dropped. This is intentional because
    the output is an empirical alpha distribution, not a strategy-count file.

    Examples
    --------
    >>> frame = pd.DataFrame({"pattern_type": ["Pure JIT"], "attacker_liq_share": [0.5]})
    >>> prepare_alpha_rows(frame, strategy="Pure JIT", source_file=Path("x.csv"), pattern_filter="Pure JIT")["alpha"].iloc[0]
    1.0
    """
    require_columns(df, ["pattern_type", "attacker_liq_share"], label=str(source_file))
    work = df.loc[df["pattern_type"].eq(pattern_filter)].copy()
    work["source_row"] = work.index.astype(int)
    work["attacker_liq_share"] = pd.to_numeric(
        work["attacker_liq_share"], errors="coerce"
    )
    work["alpha"] = alpha_from_liquidity_share(work["attacker_liq_share"])
    work = work.loc[np.isfinite(work["alpha"])].copy()
    work["log10_alpha"] = np.log10(work["alpha"])
    work["alpha_gt_1"] = work["alpha"].gt(1.0)
    work["alpha_gt_10"] = work["alpha"].gt(10.0)
    work["alpha_gt_100"] = work["alpha"].gt(100.0)
    work["strategy"] = strategy
    work["source_file"] = source_file.name

    for column in ID_COLUMNS:
        if column not in work.columns:
            work[column] = pd.NA

    return work[
        [
            "source_file",
            "source_row",
            "strategy",
            "pattern_type",
            *ID_COLUMNS,
            "attacker_liq_share",
            "alpha",
            "log10_alpha",
            "alpha_gt_1",
            "alpha_gt_10",
            "alpha_gt_100",
        ]
    ].reset_index(drop=True)


def validate_alpha_distribution(df: pd.DataFrame) -> None:
    """
    Validate the event-level alpha distribution output.

    Parameters
    ----------
    df:
        Event-level alpha dataframe produced by this script.

    Returns
    -------
    None
        Raises `ValueError` if validation fails.

    Notes
    -----
    The checks are intentionally narrow: they validate units, finite values, and
    strategy filtering without making claims about paper figures.

    Examples
    --------
    >>> validate_alpha_distribution(pd.DataFrame({"strategy": ["Pure JIT"], "pattern_type": ["Pure JIT"], "attacker_liq_share": [0.5], "alpha": [1.0], "log10_alpha": [0.0], "alpha_gt_1": [False], "alpha_gt_10": [False], "alpha_gt_100": [False]}))
    """
    required = [
        "strategy",
        "pattern_type",
        "attacker_liq_share",
        "alpha",
        "log10_alpha",
        "alpha_gt_1",
        "alpha_gt_10",
        "alpha_gt_100",
    ]
    require_columns(df, required, label="alpha output")

    if df.empty:
        raise ValueError("Alpha output is empty.")

    expected_strategies = {"Pure JIT", "JIT-Sandwich"}
    observed_strategies = set(df["strategy"].dropna().astype(str).unique())
    if observed_strategies != expected_strategies:
        raise ValueError(
            "Unexpected strategy labels in alpha output: "
            f"{sorted(observed_strategies)}"
        )

    if df["pattern_type"].eq("Classical").any():
        raise ValueError("Classical sandwich rows must not enter alpha output.")

    share = pd.to_numeric(df["attacker_liq_share"], errors="coerce")
    alpha = pd.to_numeric(df["alpha"], errors="coerce")
    log_alpha = pd.to_numeric(df["log10_alpha"], errors="coerce")
    if not (share.gt(0.0) & share.lt(1.0)).all():
        raise ValueError("All attacker_liq_share values must satisfy 0 < share < 1.")
    if not (np.isfinite(alpha).all() and alpha.gt(0.0).all()):
        raise ValueError("All alpha values must be finite and positive.")
    if not np.isfinite(log_alpha).all():
        raise ValueError("All log10_alpha values must be finite.")

    for threshold, column in [(1.0, "alpha_gt_1"), (10.0, "alpha_gt_10"), (100.0, "alpha_gt_100")]:
        expected = alpha.gt(threshold)
        observed = df[column].astype(bool)
        if not observed.equals(expected):
            raise ValueError(f"{column} does not match alpha > {threshold:g}.")


def summarize_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute by-strategy alpha summary statistics.

    Parameters
    ----------
    df:
        Validated event-level alpha dataframe.

    Returns
    -------
    pandas.DataFrame
        One row per strategy with counts, moments, quantiles, and threshold
        shares.

    Notes
    -----
    Summary values are printed for validation only; the required empirical
    artifact is the event-level CSV.

    Examples
    --------
    >>> frame = pd.DataFrame({"strategy": ["Pure JIT"], "alpha": [1.0], "alpha_gt_1": [False], "alpha_gt_10": [False], "alpha_gt_100": [False]})
    >>> summarize_alpha(frame).loc[0, "n_events"]
    1
    """
    quantiles = df.groupby("strategy")["alpha"].quantile([0.75, 0.90, 0.95, 0.99])
    quantiles = quantiles.unstack().rename(
        columns={0.75: "alpha_p75", 0.90: "alpha_p90", 0.95: "alpha_p95", 0.99: "alpha_p99"}
    )
    base = df.groupby("strategy").agg(
        n_events=("alpha", "size"),
        alpha_mean=("alpha", "mean"),
        alpha_median=("alpha", "median"),
        alpha_min=("alpha", "min"),
        alpha_max=("alpha", "max"),
        share_alpha_gt_1=("alpha_gt_1", "mean"),
        share_alpha_gt_10=("alpha_gt_10", "mean"),
        share_alpha_gt_100=("alpha_gt_100", "mean"),
    )
    return base.join(quantiles).reset_index()


def main() -> None:
    """
    Run the observed alpha distribution build.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes the event-level CSV and prints validation summaries.

    Notes
    -----
    This script does not create paper figures. Figures should be generated only
    after the event-level output has passed validation.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    """
    args = parse_args()
    jit_path = args.in_jit or discover_tidy_path(MEV_OUT_DIR, "jit_cycles_tidy", fee_value=args.fee_bps)
    sandwich_path = args.in_sand or discover_tidy_path(
        MEV_OUT_DIR, "sandwich_attacks_tidy", fee_value=args.fee_bps
    )

    jit, sandwich = load_alpha_inputs(jit_path, sandwich_path)
    rows = pd.concat(
        [
            prepare_alpha_rows(
                jit,
                strategy="Pure JIT",
                source_file=jit_path,
                pattern_filter="Pure JIT",
            ),
            prepare_alpha_rows(
                sandwich,
                strategy="JIT-Sandwich",
                source_file=sandwich_path,
                pattern_filter="JIT-Sandwich",
            ),
        ],
        ignore_index=True,
    )
    validate_alpha_distribution(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)

    summary = summarize_alpha(rows)
    print(f"Wrote {len(rows):,} event-level alpha rows to {args.out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
