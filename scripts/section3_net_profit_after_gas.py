#!/usr/bin/env python3
"""
Build gas-only net-profit diagnostics for Section 3 events.

The output keeps gross AMM profit, gas cost, and gas-only net profit explicitly
labeled.  It does not estimate bribes and does not include theory predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import DATA_DIR, MEV_OUT_DIR, discover_tidy_path
from section3_event_level_theory_vs_realized import (
    filter_reverse_backrun_profit_sample,
    jit_bundle_key,
    normalize_hash,
    reverse_bundle_key,
    sandwich_bundle_key,
)


DEFAULT_FULLGAS_PATH = (
    DATA_DIR / "raw" / "univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640_fullgas.csv"
)

OUTPUT_COLUMNS = [
    "bundle_key",
    "source_file",
    "source_row",
    "strategy",
    "block_number",
    "searcher",
    "front_tx",
    "mint_tx",
    "burn_tx",
    "back_tx",
    "controlled_txs",
    "controlled_tx_count",
    "complete_gas",
    "missing_gas_txs",
    "gross_profit_token0",
    "gross_profit_per_x0",
    "x0",
    "y0",
    "p0_raw",
    "gas_cost_wei",
    "gas_cost_token0",
    "gas_cost_per_x0",
    "net_profit_token0",
    "net_profit_per_x0",
    "gas_share_of_abs_gross",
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
        Parsed input and output paths.

    Notes
    -----
    Defaults use existing repository CSVs and do not require RPC access.

    Examples
    --------
    >>> parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description="Create gas-only net-profit diagnostics.")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--in-jit", type=Path, default=None)
    parser.add_argument("--in-sand", type=Path, default=None)
    parser.add_argument("--in-backrun", type=Path, default=None)
    parser.add_argument("--in-fullgas", type=Path, default=DEFAULT_FULLGAS_PATH)
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_net_profit_after_gas.csv",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], *, label: str) -> None:
    """
    Validate that a dataframe contains required columns.

    Parameters
    ----------
    df:
        Input dataframe.
    columns:
        Required column names.
    label:
        Dataset label used in errors.

    Returns
    -------
    None
        Raises `ValueError` if any columns are missing.

    Notes
    -----
    This keeps missing-schema errors close to the source file load.

    Examples
    --------
    >>> require_columns(pd.DataFrame({"x": [1]}), ["x"], label="demo")
    """
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def unique_hashes(values: Iterable[object]) -> list[str]:
    """
    Normalize and deduplicate transaction hashes.

    Parameters
    ----------
    values:
        Hash-like values that may include blanks or NaNs.

    Returns
    -------
    list[str]
        Lowercase hashes in first-observed order.

    Notes
    -----
    Gas is paid once per transaction, so duplicate role hashes must not be
    counted twice.

    Examples
    --------
    >>> unique_hashes(["0xA", "0xa", None])
    ['0xa']
    """
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        tx_hash = normalize_hash(value)
        if tx_hash and tx_hash not in seen:
            out.append(tx_hash)
            seen.add(tx_hash)
    return out


def load_gas_lookup(fullgas_path: Path) -> pd.DataFrame:
    """
    Load transaction-level gas costs from the fullgas event CSV.

    Parameters
    ----------
    fullgas_path:
        Raw event CSV containing gas fields and transaction hashes.

    Returns
    -------
    pandas.DataFrame
        Index by normalized `transactionHash` with `gas_cost_wei`.

    Notes
    -----
    The fullgas file is event-level.  This function collapses it to one row per
    transaction before any bundle-level summation, preventing double counting
    when a transaction emits multiple pool events.

    Examples
    --------
    >>> load_gas_lookup(Path("fullgas.csv"))  # doctest: +SKIP
    """
    usecols = ["transactionHash", "gasUsed", "gasPrice", "effectiveGasPrice"]
    gas = pd.read_csv(fullgas_path, usecols=usecols)
    require_columns(gas, usecols, label=str(fullgas_path))
    gas["transactionHash"] = gas["transactionHash"].map(normalize_hash)
    gas = gas.loc[gas["transactionHash"].ne("")].copy()
    for column in ["gasUsed", "gasPrice", "effectiveGasPrice"]:
        gas[column] = pd.to_numeric(gas[column], errors="coerce")

    # Values are repeated across pool-event rows for the same tx.  Taking max
    # keeps the non-null positive value without summing duplicated event rows.
    tx_gas = gas.groupby("transactionHash", as_index=True).agg(
        gas_used=("gasUsed", "max"),
        gas_price=("gasPrice", "max"),
        effective_gas_price=("effectiveGasPrice", "max"),
    )
    paid_price = tx_gas["effective_gas_price"].where(
        tx_gas["effective_gas_price"].notna(), tx_gas["gas_price"]
    )
    tx_gas["paid_gas_price"] = paid_price
    tx_gas["gas_cost_wei"] = tx_gas["gas_used"] * tx_gas["paid_gas_price"]
    valid = (
        np.isfinite(tx_gas["gas_used"])
        & np.isfinite(tx_gas["paid_gas_price"])
        & tx_gas["gas_used"].ge(0.0)
        & tx_gas["paid_gas_price"].ge(0.0)
    )
    return tx_gas.loc[valid, ["gas_used", "paid_gas_price", "gas_cost_wei"]].copy()


def standardize_jit(jit: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    """
    Standardize pure JIT rows for gas-only net-profit accounting.

    Parameters
    ----------
    jit:
        JIT tidy dataframe.
    source_file:
        Source CSV path.

    Returns
    -------
    pandas.DataFrame
        Event rows with controlled transaction lists and gross profit fields.

    Notes
    -----
    Controlled searcher transactions are the mint and burn transactions only;
    victim transaction gas is intentionally excluded.

    Examples
    --------
    >>> standardize_jit(pd.DataFrame(), Path("jit.csv"))  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "origin",
        "mint_tx",
        "burn_tx",
        "x0",
        "y0",
        "profit_total_token0",
        "profit_total_per_x0",
        "victim_txs",
    ]
    require_columns(jit, required, label=str(source_file))
    work = jit.loc[jit["pattern_type"].eq("Pure JIT")].copy()
    work["source_row"] = work.index.astype(int)
    controlled = [unique_hashes([row["mint_tx"], row["burn_tx"]]) for _, row in work.iterrows()]
    return pd.DataFrame(
        {
            "bundle_key": [jit_bundle_key(row) for _, row in work.iterrows()],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": "Pure JIT",
            "block_number": work["block_number"],
            "searcher": work["origin"],
            "front_tx": pd.NA,
            "mint_tx": work["mint_tx"],
            "burn_tx": work["burn_tx"],
            "back_tx": pd.NA,
            "_controlled_tx_list": controlled,
            "gross_profit_token0": work["profit_total_token0"],
            "gross_profit_per_x0": work["profit_total_per_x0"],
            "x0": work["x0"],
            "y0": work["y0"],
        }
    )


def standardize_sandwich(sandwich: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    """
    Standardize sandwich-family rows for gas-only net-profit accounting.

    Parameters
    ----------
    sandwich:
        Full sandwich tidy dataframe.
    source_file:
        Source CSV path.

    Returns
    -------
    pandas.DataFrame
        Event rows with controlled transaction lists and gross profit fields.

    Notes
    -----
    Classical sandwich gas uses front and back transactions.  JIT-sandwich gas
    also includes mint and burn transactions.  Victim transaction gas is never
    included.

    Examples
    --------
    >>> standardize_sandwich(pd.DataFrame(), Path("sand.csv"))  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "origin",
        "front_tx",
        "back_tx",
        "mint_tx",
        "burn_tx",
        "x0",
        "y0",
        "profit_token0",
        "profit_per_x0",
        "victim_txs",
    ]
    require_columns(sandwich, required, label=str(source_file))
    work = sandwich.loc[sandwich["pattern_type"].isin(["Classical", "JIT-Sandwich"])].copy()
    work["source_row"] = work.index.astype(int)
    controlled: list[list[str]] = []
    for _, row in work.iterrows():
        if row["pattern_type"] == "JIT-Sandwich":
            controlled.append(unique_hashes([row["front_tx"], row["mint_tx"], row["burn_tx"], row["back_tx"]]))
        else:
            controlled.append(unique_hashes([row["front_tx"], row["back_tx"]]))

    return pd.DataFrame(
        {
            "bundle_key": [sandwich_bundle_key(row) for _, row in work.iterrows()],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": work["pattern_type"],
            "block_number": work["block_number"],
            "searcher": work["origin"],
            "front_tx": work["front_tx"],
            "mint_tx": work["mint_tx"],
            "burn_tx": work["burn_tx"],
            "back_tx": work["back_tx"],
            "_controlled_tx_list": controlled,
            "gross_profit_token0": work["profit_token0"],
            "gross_profit_per_x0": work["profit_per_x0"],
            "x0": work["x0"],
            "y0": work["y0"],
        }
    )


def standardize_backrun(reverse: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    """
    Standardize reverse back-run rows for gas-only net-profit accounting.

    Parameters
    ----------
    reverse:
        Reverse back-run tidy dataframe.
    source_file:
        Source CSV path.

    Returns
    -------
    pandas.DataFrame
        Event rows with controlled transaction lists and gross profit fields.

    Notes
    -----
    Reverse back-run gas uses only the searcher's back-run transaction.  To
    match the Section 3 profit sample, the reverse rows are restricted to the
    high-confidence atomic subset (`reverse_label == "candidate"`) before
    gas-only net profit is computed.

    Examples
    --------
    >>> standardize_backrun(pd.DataFrame(), Path("reverse.csv"))  # doctest: +SKIP
    """
    required = [
        "block_number",
        "pattern_type",
        "arb_origin",
        "victim_tx",
        "back_tx",
        "x0",
        "y0",
        "profit_obs_token0",
        "profit_obs_per_x0",
        "reverse_label",
    ]
    require_columns(reverse, required, label=str(source_file))
    work = filter_reverse_backrun_profit_sample(reverse)
    work["source_row"] = work.index.astype(int)
    controlled = [unique_hashes([row["back_tx"]]) for _, row in work.iterrows()]
    return pd.DataFrame(
        {
            "bundle_key": [reverse_bundle_key(row) for _, row in work.iterrows()],
            "source_file": source_file.name,
            "source_row": work["source_row"],
            "strategy": "ReverseBackrun",
            "block_number": work["block_number"],
            "searcher": work["arb_origin"],
            "front_tx": pd.NA,
            "mint_tx": pd.NA,
            "burn_tx": pd.NA,
            "back_tx": work["back_tx"],
            "_controlled_tx_list": controlled,
            "gross_profit_token0": work["profit_obs_token0"],
            "gross_profit_per_x0": work["profit_obs_per_x0"],
            "x0": work["x0"],
            "y0": work["y0"],
        }
    )


def attach_gas_costs(events: pd.DataFrame, gas_lookup: pd.DataFrame) -> pd.DataFrame:
    """
    Attach gas costs and gas-only net profit to standardized events.

    Parameters
    ----------
    events:
        Standardized event dataframe with `_controlled_tx_list`, `x0`, `y0`,
        and gross profit fields.
    gas_lookup:
        Transaction-indexed dataframe returned by `load_gas_lookup`.

    Returns
    -------
    pandas.DataFrame
        Event-level gas-only output with net fields populated only for complete
        gas rows.

    Notes
    -----
    `p0_raw = y0 / x0` has raw token1 units per raw token0 unit.  Since gas cost
    is in wei, `gas_cost_token0 = gas_cost_wei / p0_raw` preserves the raw
    token units used by the tidy profit columns.

    Examples
    --------
    >>> attach_gas_costs(pd.DataFrame(), pd.DataFrame())  # doctest: +SKIP
    """
    out = events.copy()
    gas_costs: list[float] = []
    missing_values: list[str] = []
    complete_values: list[bool] = []
    controlled_strings: list[str] = []
    controlled_counts: list[int] = []

    for txs in out["_controlled_tx_list"]:
        controlled_strings.append(";".join(txs))
        controlled_counts.append(len(txs))
        missing = [tx for tx in txs if tx not in gas_lookup.index]
        if missing:
            gas_costs.append(np.nan)
            missing_values.append(";".join(missing))
            complete_values.append(False)
            continue
        gas_sum = float(gas_lookup.loc[txs, "gas_cost_wei"].sum()) if txs else np.nan
        gas_costs.append(gas_sum)
        missing_values.append("")
        complete_values.append(np.isfinite(gas_sum))

    out["controlled_txs"] = controlled_strings
    out["controlled_tx_count"] = controlled_counts
    out["complete_gas"] = complete_values
    out["missing_gas_txs"] = missing_values
    out["p0_raw"] = pd.to_numeric(out["y0"], errors="coerce") / pd.to_numeric(out["x0"], errors="coerce")
    out["gas_cost_wei"] = gas_costs
    out["gas_cost_token0"] = out["gas_cost_wei"] / out["p0_raw"]
    out["gas_cost_per_x0"] = out["gas_cost_token0"] / out["x0"]
    out.loc[~out["complete_gas"], ["gas_cost_wei", "gas_cost_token0", "gas_cost_per_x0"]] = np.nan

    out["net_profit_token0"] = out["gross_profit_token0"] - out["gas_cost_token0"]
    out["net_profit_per_x0"] = out["net_profit_token0"] / out["x0"]
    abs_gross = pd.to_numeric(out["gross_profit_token0"], errors="coerce").abs()
    out["gas_share_of_abs_gross"] = np.where(
        out["complete_gas"] & abs_gross.gt(0.0),
        out["gas_cost_token0"] / abs_gross,
        np.nan,
    )
    return out[OUTPUT_COLUMNS].copy()


def validate_net_profit_output(df: pd.DataFrame, *, expected_counts: dict[str, int]) -> None:
    """
    Validate gas-only net-profit output.

    Parameters
    ----------
    df:
        Event-level gas-only dataframe.
    expected_counts:
        Expected row counts by strategy from source inputs.

    Returns
    -------
    None
        Raises `ValueError` if validation fails.

    Notes
    -----
    The checks enforce that this artifact contains gas-only accounting and no
    theory, slippage, or bribe estimates.

    Examples
    --------
    >>> validate_net_profit_output(pd.DataFrame(), expected_counts={})  # doctest: +SKIP
    """
    require_columns(df, OUTPUT_COLUMNS, label="gas-only output")
    observed_counts = df["strategy"].value_counts().to_dict()
    if observed_counts != expected_counts:
        raise ValueError(
            f"Unexpected strategy counts. Observed {observed_counts}, expected {expected_counts}."
        )
    if df["bundle_key"].duplicated().any():
        duplicates = df.loc[df["bundle_key"].duplicated(), "bundle_key"].head().tolist()
        raise ValueError(f"Duplicate bundle keys in gas-only output: {duplicates}")

    forbidden_terms = ("bribe", "theory", "slippage", "prediction")
    forbidden_columns = [
        column for column in df.columns if any(term in column.lower() for term in forbidden_terms)
    ]
    if forbidden_columns:
        raise ValueError(
            "Gas-only output contains forbidden columns: " + ", ".join(forbidden_columns)
        )

    p0 = pd.to_numeric(df["p0_raw"], errors="coerce")
    if not (np.isfinite(p0).all() and p0.gt(0.0).all()):
        raise ValueError("All p0_raw values must be finite and positive.")

    complete = df["complete_gas"].astype(bool)
    gas_token0 = pd.to_numeric(df["gas_cost_token0"], errors="coerce")
    gross = pd.to_numeric(df["gross_profit_token0"], errors="coerce")
    net = pd.to_numeric(df["net_profit_token0"], errors="coerce")
    if not gas_token0.loc[complete].ge(0.0).all():
        raise ValueError("Complete rows must have non-negative gas_cost_token0.")
    if not np.allclose(
        net.loc[complete],
        gross.loc[complete] - gas_token0.loc[complete],
        rtol=1e-12,
        atol=1e-9,
    ):
        raise ValueError("Net profit does not equal gross profit minus gas cost.")
    if not net.loc[complete].le(gross.loc[complete] + 1e-9).all():
        raise ValueError("Net profit must not exceed gross profit after gas.")
    if df.loc[~complete, ["gas_cost_token0", "net_profit_token0", "net_profit_per_x0"]].notna().any().any():
        raise ValueError("Incomplete gas rows must keep gas and net fields missing.")


def summarize_net_profit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize gas-only net-profit diagnostics by strategy.

    Parameters
    ----------
    df:
        Validated gas-only output.

    Returns
    -------
    pandas.DataFrame
        Strategy-level coverage and profit summaries.

    Notes
    -----
    Summaries use complete-gas rows only for gas and net-profit statistics.

    Examples
    --------
    >>> summarize_net_profit(pd.DataFrame())  # doctest: +SKIP
    """
    rows: list[dict[str, object]] = []
    for strategy, group in df.groupby("strategy", sort=True):
        complete = group.loc[group["complete_gas"].astype(bool)]
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "n_complete_gas": len(complete),
                "coverage": len(complete) / len(group) if len(group) else np.nan,
                "median_gross_profit_token0": complete["gross_profit_token0"].median(),
                "median_gas_cost_token0": complete["gas_cost_token0"].median(),
                "median_net_profit_token0": complete["net_profit_token0"].median(),
                "net_positive_share": complete["net_profit_token0"].gt(0.0).mean()
                if len(complete)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """
    Run the gas-only net-profit build.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes one event-level CSV and prints validation summaries.

    Notes
    -----
    Bribe estimation is intentionally absent from this v1 artifact.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    """
    args = parse_args()
    jit_path = args.in_jit or discover_tidy_path(MEV_OUT_DIR, "jit_cycles_tidy", fee_value=args.fee_bps)
    sandwich_path = args.in_sand or discover_tidy_path(
        MEV_OUT_DIR, "sandwich_attacks_tidy", fee_value=args.fee_bps
    )
    reverse_path = args.in_backrun or discover_tidy_path(
        MEV_OUT_DIR, "reverse_backruns_tidy", fee_value=args.fee_bps
    )

    jit = pd.read_csv(jit_path)
    sandwich = pd.read_csv(sandwich_path)
    reverse = pd.read_csv(reverse_path)
    gas_lookup = load_gas_lookup(args.in_fullgas)

    events = pd.concat(
        [
            standardize_jit(jit, jit_path),
            standardize_sandwich(sandwich, sandwich_path),
            standardize_backrun(reverse, reverse_path),
        ],
        ignore_index=True,
    )
    output = attach_gas_costs(events, gas_lookup)
    expected_counts = {
        "Classical": int(sandwich["pattern_type"].eq("Classical").sum()),
        "JIT-Sandwich": int(sandwich["pattern_type"].eq("JIT-Sandwich").sum()),
        "Pure JIT": int(jit["pattern_type"].eq("Pure JIT").sum()),
        "ReverseBackrun": len(filter_reverse_backrun_profit_sample(reverse)),
    }
    validate_net_profit_output(output, expected_counts=expected_counts)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    print(f"Wrote {len(output):,} gas-only net-profit rows to {args.out}")
    print(summarize_net_profit(output).to_string(index=False))


if __name__ == "__main__":
    main()
