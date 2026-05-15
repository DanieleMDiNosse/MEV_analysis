#!/usr/bin/env python3
"""
Build tick-crossing diagnostics for Section 3 detected events.

This is Point 2A only: it classifies observed bundles by tick movement and joins
gross residuals from the event-level theory-vs-realized output.  It does not
perform full tick-aware replay.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR, discover_default_event_dataset, discover_tidy_path
from section3_event_level_theory_vs_realized import (
    filter_reverse_backrun_profit_sample,
    jit_bundle_key,
    normalize_hash,
    parse_tx_list,
    reverse_bundle_key,
    sandwich_bundle_key,
)


STATE_COLUMNS = [
    "eventType",
    "blockNumber",
    "logIndex",
    "transactionHash",
    "tick_before",
    "tick_after",
    "sqrt_before",
    "sqrt_after",
    "L_before",
    "L_after",
    "affectsActive",
    "deltaL_applied",
]

OUTPUT_COLUMNS = [
    "bundle_key",
    "source_file",
    "source_row",
    "strategy",
    "block_number",
    "searcher",
    "bundle_txs",
    "expected_bundle_tx_count",
    "matched_bundle_tx_count",
    "missing_bundle_txs",
    "state_source_file",
    "state_event_count",
    "swap_event_count",
    "crossing_swap_count",
    "crosses_tick_any",
    "max_abs_tick_move",
    "sum_abs_tick_move",
    "max_sqrt_move",
    "mean_sqrt_move",
    "active_liquidity_change_event_count",
    "has_active_liquidity_change",
    "tick_crossing_class",
    "point1_comparable",
    "point1_residual_per_x0",
    "point1_abs_residual_per_x0",
    "point1_same_sign",
    "point1_non_comparable_reason",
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
        Parsed input paths and classification thresholds.

    Notes
    -----
    The default state file is discovered with repository path helpers.  In this
    repository that currently resolves to the fuller
    `univ3_pool_events_with_origin.csv`, which has better bundle coverage than
    the shorter running-state file.

    Examples
    --------
    >>> parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description="Create tick-crossing diagnostics.")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--in-jit", type=Path, default=None)
    parser.add_argument("--in-sand", type=Path, default=None)
    parser.add_argument("--in-backrun", type=Path, default=None)
    parser.add_argument("--state-csv", type=Path, default=discover_default_event_dataset())
    parser.add_argument(
        "--point1-csv",
        type=Path,
        default=MEV_OUT_DIR / "section3_event_level_theory_vs_realized.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_tick_crossing_diagnostics.csv",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Rows per chunk when scanning the state CSV.",
    )
    parser.add_argument(
        "--local-tick-threshold",
        type=float,
        default=1.0,
        help="Maximum absolute tick move still treated as local multi-tick.",
    )
    parser.add_argument(
        "--local-sqrt-move-threshold",
        type=float,
        default=1e-4,
        help="Maximum relative sqrt-price move still treated as local multi-tick.",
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
        Raises `ValueError` if columns are missing.

    Notes
    -----
    State files are large, so failing early on a small header sample is useful.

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
        Hash-like values.

    Returns
    -------
    list[str]
        Lowercase hashes in first-observed order.

    Notes
    -----
    Bundle matching is transaction-level; repeated victim hashes should not
    inflate missing-match counts.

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


def build_bundle_table(jit: pd.DataFrame, sandwich: pd.DataFrame, reverse: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per detected bundle with all transaction hashes.

    Parameters
    ----------
    jit:
        Pure JIT tidy dataframe.
    sandwich:
        Classical and JIT-sandwich tidy dataframe.
    reverse:
        Reverse back-run tidy dataframe.

    Returns
    -------
    pandas.DataFrame
        Bundle table containing keys, strategy labels, and transaction lists.

    Notes
    -----
    The bundle keys match Point 1 so residuals can be joined without
    recomputing theory in this script.

    Examples
    --------
    >>> build_bundle_table(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())  # doctest: +SKIP
    """
    frames: list[pd.DataFrame] = []

    require_columns(
        jit,
        ["block_number", "pattern_type", "origin", "mint_tx", "burn_tx", "victim_txs"],
        label="jit",
    )
    jit_work = jit.loc[jit["pattern_type"].eq("Pure JIT")].copy()
    jit_work["source_row"] = jit_work.index.astype(int)
    jit_rows = []
    for _, row in jit_work.iterrows():
        txs = unique_hashes([row["mint_tx"], *parse_tx_list(row["victim_txs"]), row["burn_tx"]])
        jit_rows.append(
            {
                "bundle_key": jit_bundle_key(row),
                "source_file": "jit_cycles_tidy_5.csv",
                "source_row": row["source_row"],
                "strategy": "Pure JIT",
                "block_number": int(row["block_number"]),
                "searcher": row["origin"],
                "_bundle_tx_list": txs,
            }
        )
    frames.append(pd.DataFrame(jit_rows))

    require_columns(
        sandwich,
        [
            "block_number",
            "pattern_type",
            "origin",
            "front_tx",
            "mint_tx",
            "burn_tx",
            "back_tx",
            "victim_txs",
        ],
        label="sandwich",
    )
    sand_work = sandwich.loc[sandwich["pattern_type"].isin(["Classical", "JIT-Sandwich"])].copy()
    sand_work["source_row"] = sand_work.index.astype(int)
    sand_rows = []
    for _, row in sand_work.iterrows():
        if row["pattern_type"] == "JIT-Sandwich":
            raw_txs = [
                row["front_tx"],
                row["mint_tx"],
                *parse_tx_list(row["victim_txs"]),
                row["burn_tx"],
                row["back_tx"],
            ]
        else:
            raw_txs = [row["front_tx"], *parse_tx_list(row["victim_txs"]), row["back_tx"]]
        sand_rows.append(
            {
                "bundle_key": sandwich_bundle_key(row),
                "source_file": "sandwich_attacks_tidy_5.csv",
                "source_row": row["source_row"],
                "strategy": row["pattern_type"],
                "block_number": int(row["block_number"]),
                "searcher": row["origin"],
                "_bundle_tx_list": unique_hashes(raw_txs),
            }
        )
    frames.append(pd.DataFrame(sand_rows))

    require_columns(
        reverse,
        ["block_number", "pattern_type", "arb_origin", "victim_tx", "back_tx", "reverse_label"],
        label="reverse",
    )
    reverse_work = filter_reverse_backrun_profit_sample(reverse)
    reverse_work["source_row"] = reverse_work.index.astype(int)
    reverse_rows = []
    for _, row in reverse_work.iterrows():
        reverse_rows.append(
            {
                "bundle_key": reverse_bundle_key(row),
                "source_file": "reverse_backruns_tidy_5.csv",
                "source_row": row["source_row"],
                "strategy": "ReverseBackrun",
                "block_number": int(row["block_number"]),
                "searcher": row["arb_origin"],
                "_bundle_tx_list": unique_hashes([row["victim_tx"], row["back_tx"]]),
            }
        )
    frames.append(pd.DataFrame(reverse_rows))

    bundles = pd.concat(frames, ignore_index=True)
    bundles["bundle_txs"] = bundles["_bundle_tx_list"].map(lambda txs: ";".join(txs))
    bundles["expected_bundle_tx_count"] = bundles["_bundle_tx_list"].map(len)
    return bundles


def build_bundle_event_table(bundles: pd.DataFrame) -> pd.DataFrame:
    """
    Expand bundle rows to one row per bundle transaction.

    Parameters
    ----------
    bundles:
        Bundle table from `build_bundle_table`.

    Returns
    -------
    pandas.DataFrame
        Long dataframe with `bundle_key`, `block_number`, and normalized tx hash.

    Notes
    -----
    This table is used to join many pool events back to their parent bundle.

    Examples
    --------
    >>> build_bundle_event_table(pd.DataFrame({"bundle_key": ["b"], "block_number": [1], "_bundle_tx_list": [["0x1"]]})).shape[0]
    1
    """
    rows: list[dict[str, object]] = []
    for _, row in bundles.iterrows():
        for tx_hash in row["_bundle_tx_list"]:
            rows.append(
                {
                    "bundle_key": row["bundle_key"],
                    "block_number": int(row["block_number"]),
                    "transaction_hash": tx_hash,
                }
            )
    return pd.DataFrame(rows)


def load_state_events(state_csv: Path, tx_hashes: set[str], *, chunksize: int) -> pd.DataFrame:
    """
    Load state events matching bundle transaction hashes.

    Parameters
    ----------
    state_csv:
        Event-level state CSV containing tick/sqrt/liquidity before and after.
    tx_hashes:
        Normalized transaction hashes needed for diagnostics.
    chunksize:
        Number of rows per chunk while scanning the CSV.

    Returns
    -------
    pandas.DataFrame
        State rows whose transaction hash appears in `tx_hashes`.

    Notes
    -----
    Chunking avoids repeatedly passing large pandas objects around and keeps
    memory use predictable.

    Examples
    --------
    >>> load_state_events(Path("state.csv"), {"0x1"}, chunksize=1000)  # doctest: +SKIP
    """
    header = pd.read_csv(state_csv, nrows=0)
    require_columns(header, STATE_COLUMNS, label=str(state_csv))
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(state_csv, usecols=STATE_COLUMNS, chunksize=chunksize):
        chunk["transaction_hash"] = chunk["transactionHash"].map(normalize_hash)
        matched = chunk.loc[chunk["transaction_hash"].isin(tx_hashes)].copy()
        if not matched.empty:
            chunks.append(matched)
    if not chunks:
        return pd.DataFrame(columns=[*STATE_COLUMNS, "transaction_hash"])
    out = pd.concat(chunks, ignore_index=True)
    out["blockNumber"] = pd.to_numeric(out["blockNumber"], errors="coerce").astype("Int64")
    out["logIndex"] = pd.to_numeric(out["logIndex"], errors="coerce")
    for column in ["tick_before", "tick_after", "sqrt_before", "sqrt_after", "L_before", "L_after", "deltaL_applied"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out.sort_values(["blockNumber", "logIndex"]).reset_index(drop=True)


def coerce_bool(series: pd.Series) -> pd.Series:
    """
    Coerce mixed boolean-like values to bool.

    Parameters
    ----------
    series:
        Input series containing booleans, strings, numbers, or missing values.

    Returns
    -------
    pandas.Series
        Boolean series where only explicit truthy values are true.

    Notes
    -----
    CSV round-trips can turn booleans into strings, so diagnostics should not
    rely on pandas' default object truthiness.

    Examples
    --------
    >>> coerce_bool(pd.Series(["True", "false", 1, 0])).tolist()
    [True, False, True, False]
    """
    text = series.astype(str).str.strip().str.lower()
    return text.isin(["true", "1", "yes"])


def classify_tick_crossing(
    crosses_tick_any: bool,
    max_abs_tick_move: float,
    max_sqrt_move: float,
    *,
    local_tick_threshold: float,
    local_sqrt_move_threshold: float,
) -> str:
    """
    Classify one bundle's tick movement.

    Parameters
    ----------
    crosses_tick_any:
        Whether any swap has `tick_before != tick_after`.
    max_abs_tick_move:
        Maximum absolute tick-index movement among bundle swaps.
    max_sqrt_move:
        Maximum relative square-root-price movement among bundle swaps.
    local_tick_threshold:
        Largest tick move still called local.
    local_sqrt_move_threshold:
        Largest relative sqrt-price move still called local.

    Returns
    -------
    str
        One of `single_tick`, `local_multi_tick`, or `relevant_multi_tick`.

    Notes
    -----
    Active liquidity changes are reported separately rather than folded into
    this class, because JIT mint/burn activity is expected by construction.

    Examples
    --------
    >>> classify_tick_crossing(False, 0.0, 0.0, local_tick_threshold=1, local_sqrt_move_threshold=1e-4)
    'single_tick'
    """
    if not crosses_tick_any:
        return "single_tick"
    if (
        np.isfinite(max_abs_tick_move)
        and np.isfinite(max_sqrt_move)
        and max_abs_tick_move <= local_tick_threshold
        and max_sqrt_move <= local_sqrt_move_threshold
    ):
        return "local_multi_tick"
    return "relevant_multi_tick"


def summarize_tick_diagnostics(
    bundles: pd.DataFrame,
    bundle_events: pd.DataFrame,
    state_events: pd.DataFrame,
    *,
    state_source_file: Path,
    local_tick_threshold: float,
    local_sqrt_move_threshold: float,
) -> pd.DataFrame:
    """
    Summarize tick movement and liquidity changes by bundle.

    Parameters
    ----------
    bundles:
        One-row-per-bundle table.
    bundle_events:
        One-row-per-bundle-transaction table.
    state_events:
        Filtered state rows matching bundle transactions.
    state_source_file:
        State CSV path used for provenance.
    local_tick_threshold:
        Tick threshold for local multi-tick classification.
    local_sqrt_move_threshold:
        Relative sqrt-price threshold for local multi-tick classification.

    Returns
    -------
    pandas.DataFrame
        Event-level tick diagnostics, one row per detected bundle.

    Notes
    -----
    Matching is by transaction hash and block number.  Multiple pool events in
    one transaction are preserved and sorted by `logIndex`.

    Examples
    --------
    >>> summarize_tick_diagnostics(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), state_source_file=Path("x.csv"), local_tick_threshold=1, local_sqrt_move_threshold=1e-4)  # doctest: +SKIP
    """
    if state_events.empty:
        matched = pd.DataFrame()
    else:
        matched = bundle_events.merge(
            state_events,
            left_on=["block_number", "transaction_hash"],
            right_on=["blockNumber", "transaction_hash"],
            how="inner",
        ).sort_values(["bundle_key", "logIndex"])

    rows: list[dict[str, object]] = []
    grouped = matched.groupby("bundle_key", sort=False) if not matched.empty else {}
    for _, bundle in bundles.iterrows():
        bundle_key = bundle["bundle_key"]
        events = grouped.get_group(bundle_key).copy() if bundle_key in grouped.groups else pd.DataFrame()
        matched_txs = set(events["transaction_hash"].dropna().astype(str).unique()) if not events.empty else set()
        expected_txs = set(bundle["_bundle_tx_list"])
        missing_txs = sorted(expected_txs.difference(matched_txs))

        if events.empty:
            swap_events = pd.DataFrame()
            active_liquidity_change_count = 0
        else:
            event_type = events["eventType"].astype(str).str.lower()
            swap_events = events.loc[event_type.str.startswith("swap")].copy()
            affects_active = coerce_bool(events["affectsActive"])
            delta_l = pd.to_numeric(events["deltaL_applied"], errors="coerce").fillna(0.0)
            active_liquidity_change_count = int((affects_active & delta_l.ne(0.0)).sum())

        if swap_events.empty:
            crossing_swap_count = 0
            max_abs_tick_move = np.nan
            sum_abs_tick_move = np.nan
            max_sqrt_move = np.nan
            mean_sqrt_move = np.nan
            crosses_tick_any = False
            tick_class = "no_swap_events"
        else:
            tick_before = pd.to_numeric(swap_events["tick_before"], errors="coerce")
            tick_after = pd.to_numeric(swap_events["tick_after"], errors="coerce")
            sqrt_before = pd.to_numeric(swap_events["sqrt_before"], errors="coerce")
            sqrt_after = pd.to_numeric(swap_events["sqrt_after"], errors="coerce")
            finite_state = (
                np.isfinite(tick_before)
                & np.isfinite(tick_after)
                & np.isfinite(sqrt_before)
                & np.isfinite(sqrt_after)
                & sqrt_before.gt(0.0)
            )
            tick_move = (tick_after - tick_before).abs().where(finite_state)
            sqrt_move = ((sqrt_after - sqrt_before).abs() / sqrt_before).where(finite_state)
            crossing = tick_move.gt(0.0)
            crossing_swap_count = int(crossing.sum())
            max_abs_tick_move = float(tick_move.max()) if tick_move.notna().any() else np.nan
            sum_abs_tick_move = float(tick_move.sum()) if tick_move.notna().any() else np.nan
            max_sqrt_move = float(sqrt_move.max()) if sqrt_move.notna().any() else np.nan
            mean_sqrt_move = float(sqrt_move.mean()) if sqrt_move.notna().any() else np.nan
            crosses_tick_any = crossing_swap_count > 0
            tick_class = classify_tick_crossing(
                crosses_tick_any,
                max_abs_tick_move,
                max_sqrt_move,
                local_tick_threshold=local_tick_threshold,
                local_sqrt_move_threshold=local_sqrt_move_threshold,
            )

        rows.append(
            {
                "bundle_key": bundle_key,
                "source_file": bundle["source_file"],
                "source_row": bundle["source_row"],
                "strategy": bundle["strategy"],
                "block_number": bundle["block_number"],
                "searcher": bundle["searcher"],
                "bundle_txs": bundle["bundle_txs"],
                "expected_bundle_tx_count": bundle["expected_bundle_tx_count"],
                "matched_bundle_tx_count": len(matched_txs),
                "missing_bundle_txs": ";".join(missing_txs),
                "state_source_file": state_source_file.name,
                "state_event_count": len(events),
                "swap_event_count": len(swap_events),
                "crossing_swap_count": crossing_swap_count,
                "crosses_tick_any": crosses_tick_any,
                "max_abs_tick_move": max_abs_tick_move,
                "sum_abs_tick_move": sum_abs_tick_move,
                "max_sqrt_move": max_sqrt_move,
                "mean_sqrt_move": mean_sqrt_move,
                "active_liquidity_change_event_count": active_liquidity_change_count,
                "has_active_liquidity_change": active_liquidity_change_count > 0,
                "tick_crossing_class": tick_class,
            }
        )
    return pd.DataFrame(rows)


def join_point1_residuals(diagnostics: pd.DataFrame, point1_csv: Path) -> pd.DataFrame:
    """
    Join gross Point 1 residuals onto tick diagnostics.

    Parameters
    ----------
    diagnostics:
        Tick diagnostics dataframe.
    point1_csv:
        Event-level theory-vs-realized CSV from Point 1.

    Returns
    -------
    pandas.DataFrame
        Diagnostics with gross residual columns added.

    Notes
    -----
    Only residual and comparability fields are joined.  This script does not
    recompute theory and does not join gas or net-profit fields.

    Examples
    --------
    >>> join_point1_residuals(pd.DataFrame(), Path("point1.csv"))  # doctest: +SKIP
    """
    point1 = pd.read_csv(point1_csv)
    required = [
        "bundle_key",
        "comparable",
        "residual_per_x0",
        "abs_residual_per_x0",
        "same_sign",
        "non_comparable_reason",
    ]
    require_columns(point1, required, label=str(point1_csv))
    if point1["bundle_key"].duplicated().any():
        raise ValueError("Point 1 output has duplicate bundle_key values.")
    residuals = point1[required].rename(
        columns={
            "comparable": "point1_comparable",
            "residual_per_x0": "point1_residual_per_x0",
            "abs_residual_per_x0": "point1_abs_residual_per_x0",
            "same_sign": "point1_same_sign",
            "non_comparable_reason": "point1_non_comparable_reason",
        }
    )
    out = diagnostics.merge(residuals, on="bundle_key", how="left", validate="one_to_one")
    if out["point1_comparable"].isna().any():
        missing = out.loc[out["point1_comparable"].isna(), "bundle_key"].head().tolist()
        raise ValueError(f"Missing Point 1 residuals for bundle keys: {missing}")
    return out[OUTPUT_COLUMNS].copy()


def validate_tick_diagnostics(df: pd.DataFrame, *, expected_counts: dict[str, int]) -> None:
    """
    Validate tick-crossing diagnostics.

    Parameters
    ----------
    df:
        Event-level tick diagnostics with Point 1 residual columns.
    expected_counts:
        Expected row counts by strategy from source inputs.

    Returns
    -------
    None
        Raises `ValueError` if validation fails.

    Notes
    -----
    The output must remain diagnostic-only: no gas, net-profit, bribe, or
    slippage columns are allowed.

    Examples
    --------
    >>> validate_tick_diagnostics(pd.DataFrame(), expected_counts={})  # doctest: +SKIP
    """
    require_columns(df, OUTPUT_COLUMNS, label="tick diagnostics")
    observed_counts = df["strategy"].value_counts().to_dict()
    if observed_counts != expected_counts:
        raise ValueError(
            f"Unexpected strategy counts. Observed {observed_counts}, expected {expected_counts}."
        )
    if df["bundle_key"].duplicated().any():
        duplicates = df.loc[df["bundle_key"].duplicated(), "bundle_key"].head().tolist()
        raise ValueError(f"Duplicate bundle keys in tick diagnostics: {duplicates}")

    forbidden_terms = ("gas", "bribe", "slippage", "net_profit")
    forbidden_columns = [
        column for column in df.columns if any(term in column.lower() for term in forbidden_terms)
    ]
    if forbidden_columns:
        raise ValueError(
            "Tick diagnostics output contains forbidden columns: " + ", ".join(forbidden_columns)
        )

    if df["missing_bundle_txs"].astype(str).str.len().gt(0).any():
        missing_count = int(df["missing_bundle_txs"].astype(str).str.len().gt(0).sum())
        raise ValueError(f"{missing_count} bundles have unmatched transaction hashes in state data.")

    if not df["tick_crossing_class"].isin(
        ["single_tick", "local_multi_tick", "relevant_multi_tick", "no_swap_events"]
    ).all():
        raise ValueError("Unexpected tick_crossing_class value.")

    swap_mask = df["swap_event_count"].gt(0)
    for column in ["max_abs_tick_move", "max_sqrt_move", "mean_sqrt_move"]:
        values = pd.to_numeric(df.loc[swap_mask, column], errors="coerce")
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must be finite for bundles with swap events.")

    comparable = df["point1_comparable"].astype(bool)
    residual = pd.to_numeric(df["point1_residual_per_x0"], errors="coerce")
    if not np.isfinite(residual.loc[comparable]).all():
        raise ValueError("Comparable Point 1 rows must have finite residuals.")


def summarize_tick_classes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize tick classes by strategy.

    Parameters
    ----------
    df:
        Validated tick diagnostics dataframe.

    Returns
    -------
    pandas.DataFrame
        Counts and shares of tick-crossing classes by strategy.

    Notes
    -----
    Summary statistics are printed for inspection only; paper figures are not
    created by this script.

    Examples
    --------
    >>> summarize_tick_classes(pd.DataFrame())  # doctest: +SKIP
    """
    rows: list[dict[str, object]] = []
    for strategy, group in df.groupby("strategy", sort=True):
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "tick_cross_share": group["crosses_tick_any"].mean(),
                "median_abs_residual_per_x0": group["point1_abs_residual_per_x0"].median(),
                "single_tick_share": group["tick_crossing_class"].eq("single_tick").mean(),
                "local_multi_tick_share": group["tick_crossing_class"].eq("local_multi_tick").mean(),
                "relevant_multi_tick_share": group["tick_crossing_class"].eq("relevant_multi_tick").mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """
    Run the tick-crossing diagnostics build.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes one event-level diagnostics CSV and prints summary statistics.

    Notes
    -----
    Full tick-aware replay remains deferred until these diagnostics show that
    tick movement materially explains gross residuals.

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
    bundles = build_bundle_table(jit, sandwich, reverse)
    bundle_events = build_bundle_event_table(bundles)
    tx_hashes = set(bundle_events["transaction_hash"])
    state_events = load_state_events(args.state_csv, tx_hashes, chunksize=args.chunksize)
    diagnostics = summarize_tick_diagnostics(
        bundles,
        bundle_events,
        state_events,
        state_source_file=args.state_csv,
        local_tick_threshold=args.local_tick_threshold,
        local_sqrt_move_threshold=args.local_sqrt_move_threshold,
    )
    diagnostics = join_point1_residuals(diagnostics, args.point1_csv)

    expected_counts = {
        "Classical": int(sandwich["pattern_type"].eq("Classical").sum()),
        "JIT-Sandwich": int(sandwich["pattern_type"].eq("JIT-Sandwich").sum()),
        "Pure JIT": int(jit["pattern_type"].eq("Pure JIT").sum()),
        "ReverseBackrun": len(filter_reverse_backrun_profit_sample(reverse)),
    }
    validate_tick_diagnostics(diagnostics, expected_counts=expected_counts)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(args.out, index=False)
    print(f"Wrote {len(diagnostics):,} tick-crossing diagnostic rows to {args.out}")
    print(summarize_tick_classes(diagnostics).to_string(index=False))
    print("Tick-crossing classes:")
    print(diagnostics.groupby(["strategy", "tick_crossing_class"]).size().to_string())


if __name__ == "__main__":
    main()
