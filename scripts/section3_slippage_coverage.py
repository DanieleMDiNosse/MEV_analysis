#!/usr/bin/env python3
"""
Prepare and summarize calldata slippage coverage for Section 3 victim swaps.

This script builds the decoder input, joins optional decoder output back to
detected events, and writes coverage diagnostics.  It never uses the old empty
`mev_out/slippage.csv` file as empirical evidence.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import DATA_DIR, MEV_OUT_DIR, REPO_ROOT, discover_default_event_dataset, discover_tidy_path
from mev_pipeline.theory import (
    eps_max_under_slippage,
    eps_max_under_slippage_jit,
    mixed_theta_self,
    sandwich_profit_star,
)
from section3_event_level_theory_vs_realized import (
    alpha_from_liquidity_share,
    filter_reverse_backrun_profit_sample,
    jit_bundle_key,
    normalize_hash,
    parse_tx_list,
    reverse_bundle_key,
    sandwich_bundle_key,
)


OUTPUT_COLUMNS = [
    "bundle_key",
    "source_file",
    "source_row",
    "strategy",
    "block_number",
    "searcher",
    "victim_tx_count",
    "victim_txs",
    "decoder_input_matched_tx_count",
    "decoded_tx_count",
    "finite_slippage_tx_count",
    "event_any_finite_slippage",
    "event_all_finite_slippage",
    "mean_slippage_bps",
    "median_slippage_bps",
    "min_slippage_bps",
    "max_slippage_bps",
    "gamma_event_min",
    "coverage_decision",
    "sigma_gross",
    "eps_gross",
    "attacker_liq_share",
    "alpha",
    "r",
    "eps_max_classic_gamma_event",
    "eps_max_jit_gamma_event",
    "sandwich_ceiling_gamma_event",
    "mixed_slippage_feasible_gamma_event",
]

SUMMARY_COLUMNS = [
    "strategy",
    "n_events",
    "victim_links",
    "unique_victim_txs",
    "decoder_input_matched_unique_txs",
    "decoded_unique_txs",
    "finite_slippage_unique_txs",
    "event_any_finite_slippage_share",
    "event_all_finite_slippage_share",
    "finite_unique_tx_coverage",
    "coverage_decision",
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
        Parsed input/output paths and decoder options.

    Notes
    -----
    Decoder execution is optional because it performs historical-state RPC calls
    and can be expensive/rate-limited on public endpoints.

    Examples
    --------
    >>> parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description="Create Section 3 slippage coverage diagnostics.")
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--in-jit", type=Path, default=None)
    parser.add_argument("--in-sand", type=Path, default=None)
    parser.add_argument("--in-backrun", type=Path, default=None)
    parser.add_argument("--event-csv", type=Path, default=discover_default_event_dataset())
    parser.add_argument(
        "--decoder-input-out",
        type=Path,
        default=DATA_DIR / "interim" / "section3_victim_swap_hashes.csv",
    )
    parser.add_argument(
        "--slippage-csv",
        type=Path,
        default=MEV_OUT_DIR / "section3_victim_slippage.csv",
    )
    parser.add_argument(
        "--event-slippage-cache",
        type=Path,
        default=None,
        help=(
            "Optional prior event-level or complete-parameter CSV with decoded "
            "slippage fields keyed by bundle_key. Use only as an explicit "
            "provenance-preserving fallback when the transaction-level decoder "
            "output is unavailable."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_slippage_event_level.csv",
    )
    parser.add_argument(
        "--coverage-summary-out",
        type=Path,
        default=MEV_OUT_DIR / "section3_slippage_coverage_summary.csv",
    )
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument(
        "--run-decoder",
        action="store_true",
        help="Run scripts/fetch_slippage_from_tx.py after writing decoder input.",
    )
    parser.add_argument(
        "--sandwich-grid-n",
        type=int,
        default=128,
        help="Grid size for event-gamma sandwich ceiling recalculation.",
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
        Required columns.
    label:
        Dataset label used in errors.

    Returns
    -------
    None
        Raises `ValueError` if columns are missing.

    Notes
    -----
    This keeps schema drift explicit before downstream coverage calculations.

    Examples
    --------
    >>> require_columns(pd.DataFrame({"x": [1]}), ["x"], label="demo")
    """
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def slippage_coverage_decision(coverage: float) -> str:
    """
    Classify slippage coverage using the plan thresholds.

    Parameters
    ----------
    coverage:
        Fraction of relevant units with finite decoded slippage.

    Returns
    -------
    str
        `coverage_only`, `subsample_only`, or `stronger_robustness`.

    Notes
    -----
    These thresholds come directly from the empirical extensions plan.

    Examples
    --------
    >>> slippage_coverage_decision(0.2)
    'coverage_only'
    """
    if not np.isfinite(coverage) or coverage < 0.30:
        return "coverage_only"
    if coverage < 0.60:
        return "subsample_only"
    return "stronger_robustness"


def build_victim_hash_frame(
    jit: pd.DataFrame,
    sandwich: pd.DataFrame,
    reverse: pd.DataFrame,
    *,
    jit_path: Path,
    sandwich_path: Path,
    reverse_path: Path,
) -> pd.DataFrame:
    """
    Build one row per detected victim transaction link.

    Parameters
    ----------
    jit:
        Pure JIT tidy dataframe.
    sandwich:
        Classical and JIT-sandwich tidy dataframe.
    reverse:
        Reverse back-run tidy dataframe.
    jit_path:
        JIT source path.
    sandwich_path:
        Sandwich source path.
    reverse_path:
        Reverse source path.

    Returns
    -------
    pandas.DataFrame
        Victim-link dataframe with bundle keys, strategy labels, and normalized
        victim transaction hashes.

    Notes
    -----
    Multiple victim swaps in one detected event remain separate links.  Event
    coverage is aggregated later.  Reverse back-run links use the same
    candidate-only profit-analysis sample as the gross, gas, and tick
    diagnostics.

    Examples
    --------
    >>> build_victim_hash_frame(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), jit_path=Path("j"), sandwich_path=Path("s"), reverse_path=Path("r"))  # doctest: +SKIP
    """
    rows: list[dict[str, object]] = []

    require_columns(
        jit,
        ["block_number", "pattern_type", "origin", "mint_tx", "burn_tx", "victim_txs", "sigma_gross", "r", "attacker_liq_share"],
        label=str(jit_path),
    )
    jit_work = jit.loc[jit["pattern_type"].eq("Pure JIT")].copy()
    jit_work["source_row"] = jit_work.index.astype(int)
    jit_work["alpha"] = alpha_from_liquidity_share(jit_work["attacker_liq_share"])
    for _, row in jit_work.iterrows():
        for victim_tx in parse_tx_list(row["victim_txs"]):
            rows.append(
                {
                    "bundle_key": jit_bundle_key(row),
                    "source_file": jit_path.name,
                    "source_row": row["source_row"],
                    "strategy": "Pure JIT",
                    "block_number": int(row["block_number"]),
                    "searcher": row["origin"],
                    "victim_tx": victim_tx,
                    "sigma_gross": row["sigma_gross"],
                    "eps_gross": np.nan,
                    "attacker_liq_share": row["attacker_liq_share"],
                    "alpha": row["alpha"],
                    "r": row["r"],
                }
            )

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
            "sigma_gross",
            "eps_gross",
            "attacker_liq_share",
            "r",
        ],
        label=str(sandwich_path),
    )
    sand_work = sandwich.loc[sandwich["pattern_type"].isin(["Classical", "JIT-Sandwich"])].copy()
    sand_work["source_row"] = sand_work.index.astype(int)
    alpha = alpha_from_liquidity_share(sand_work["attacker_liq_share"])
    sand_work["alpha"] = alpha
    for _, row in sand_work.iterrows():
        for victim_tx in parse_tx_list(row["victim_txs"]):
            rows.append(
                {
                    "bundle_key": sandwich_bundle_key(row),
                    "source_file": sandwich_path.name,
                    "source_row": row["source_row"],
                    "strategy": row["pattern_type"],
                    "block_number": int(row["block_number"]),
                    "searcher": row["origin"],
                    "victim_tx": victim_tx,
                    "sigma_gross": row["sigma_gross"],
                    "eps_gross": row["eps_gross"],
                    "attacker_liq_share": row["attacker_liq_share"],
                    "alpha": row["alpha"],
                    "r": row["r"],
                }
            )

    require_columns(
        reverse,
        ["block_number", "pattern_type", "arb_origin", "victim_tx", "back_tx", "sigma_gross", "r", "reverse_label"],
        label=str(reverse_path),
    )
    reverse_work = filter_reverse_backrun_profit_sample(reverse)
    reverse_work["source_row"] = reverse_work.index.astype(int)
    for _, row in reverse_work.iterrows():
        rows.append(
            {
                "bundle_key": reverse_bundle_key(row),
                "source_file": reverse_path.name,
                "source_row": row["source_row"],
                "strategy": "ReverseBackrun",
                "block_number": int(row["block_number"]),
                "searcher": row["arb_origin"],
                "victim_tx": normalize_hash(row["victim_tx"]),
                "sigma_gross": row["sigma_gross"],
                "eps_gross": np.nan,
                "attacker_liq_share": np.nan,
                "alpha": np.nan,
                "r": row["r"],
            }
        )

    out = pd.DataFrame(rows)
    out = out.loc[out["victim_tx"].astype(str).str.len().gt(0)].copy()
    return out.reset_index(drop=True)


def normalize_swap_event_type(amount0: object, amount1: object) -> str | None:
    """
    Infer the decoder event type from pool amount signs.

    Parameters
    ----------
    amount0:
        Pool `amount0` delta.
    amount1:
        Pool `amount1` delta.

    Returns
    -------
    str | None
        `swap_x2y`, `swap_y2x`, or None if signs do not identify a swap.

    Notes
    -----
    The existing decoder filters for these normalized eventType values, while
    the repository event CSVs store Uniswap swaps as `Swap`.

    Examples
    --------
    >>> normalize_swap_event_type(1, -1)
    'swap_x2y'
    """
    a0 = pd.to_numeric(pd.Series([amount0]), errors="coerce").iloc[0]
    a1 = pd.to_numeric(pd.Series([amount1]), errors="coerce").iloc[0]
    if not (np.isfinite(a0) and np.isfinite(a1)):
        return None
    if a0 > 0.0 and a1 < 0.0:
        return "swap_x2y"
    if a0 < 0.0 and a1 > 0.0:
        return "swap_y2x"
    return None


def load_matching_swap_rows(event_csv: Path, tx_hashes: set[str], *, chunksize: int) -> pd.DataFrame:
    """
    Load event rows matching victim transaction hashes.

    Parameters
    ----------
    event_csv:
        Event CSV with `eventType`, `transactionHash`, `amount0`, and `amount1`.
    tx_hashes:
        Normalized victim transaction hashes.
    chunksize:
        Number of rows per chunk while scanning the event CSV.

    Returns
    -------
    pandas.DataFrame
        Matching swap rows with normalized decoder event types.

    Notes
    -----
    Only rows whose amount signs identify a token0-to-token1 or token1-to-token0
    swap are usable as decoder input.

    Examples
    --------
    >>> load_matching_swap_rows(Path("events.csv"), {"0x1"}, chunksize=1000)  # doctest: +SKIP
    """
    required = ["eventType", "transactionHash", "amount0", "amount1"]
    header = pd.read_csv(event_csv, nrows=0)
    require_columns(header, required, label=str(event_csv))
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(event_csv, usecols=required, chunksize=chunksize):
        chunk["transaction_hash"] = chunk["transactionHash"].map(normalize_hash)
        matched = chunk.loc[chunk["transaction_hash"].isin(tx_hashes)].copy()
        if matched.empty:
            continue
        matched["decoder_eventType"] = [
            normalize_swap_event_type(a0, a1) for a0, a1 in zip(matched["amount0"], matched["amount1"])
        ]
        matched = matched.loc[matched["decoder_eventType"].notna()].copy()
        if not matched.empty:
            chunks.append(matched)
    if not chunks:
        return pd.DataFrame(columns=[*required, "transaction_hash", "decoder_eventType"])
    return pd.concat(chunks, ignore_index=True)


def write_decoder_input(victim_links: pd.DataFrame, swap_rows: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """
    Write the normalized decoder input CSV.

    Parameters
    ----------
    victim_links:
        Victim-link dataframe.
    swap_rows:
        Matching swap rows from the event CSV.
    out_path:
        Output path for decoder input.

    Returns
    -------
    pandas.DataFrame
        Unique decoder input rows, one per victim transaction hash.

    Notes
    -----
    Extra provenance columns are retained for coverage analysis.  The existing
    decoder only requires `eventType` and `transactionHash`.

    Examples
    --------
    >>> write_decoder_input(pd.DataFrame(), pd.DataFrame(), Path("x.csv"))  # doctest: +SKIP
    """
    if swap_rows.empty:
        decoder = pd.DataFrame(
            columns=["eventType", "transactionHash", "n_pool_swap_rows", "strategies", "bundle_count"]
        )
    else:
        by_tx = swap_rows.groupby("transaction_hash", sort=True).agg(
            eventType=("decoder_eventType", "first"),
            transactionHash=("transaction_hash", "first"),
            n_pool_swap_rows=("decoder_eventType", "size"),
        )
        provenance = victim_links.groupby("victim_tx").agg(
            strategies=("strategy", lambda values: ";".join(sorted(set(map(str, values))))),
            bundle_count=("bundle_key", "nunique"),
        )
        decoder = by_tx.join(provenance, how="left").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    decoder.to_csv(out_path, index=False)
    return decoder


def run_decoder_if_requested(decoder_input: Path, slippage_csv: Path, *, run_decoder: bool) -> None:
    """
    Optionally run the existing calldata decoder.

    Parameters
    ----------
    decoder_input:
        Normalized decoder input CSV.
    slippage_csv:
        Output CSV for decoder results.
    run_decoder:
        Whether to execute the decoder subprocess.

    Returns
    -------
    None
        Runs the decoder only when requested.

    Notes
    -----
    The decoder creates its own shared mainnet Web3 provider. It uses
    `MEV_RPC_URLS`/`WEB3_PROVIDER_URI` when present and otherwise falls back to
    the public RPC defaults shared with the other enrichment scripts.

    Examples
    --------
    >>> run_decoder_if_requested(Path("in.csv"), Path("out.csv"), run_decoder=False)
    """
    if not run_decoder:
        return
    decoder_script = REPO_ROOT / "scripts" / "fetch_slippage_from_tx.py"
    slippage_csv.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(decoder_script),
            "--csv",
            str(decoder_input),
            "--out",
            str(slippage_csv),
        ],
        check=True,
    )


def load_slippage_results(slippage_csv: Path, unique_victim_txs: set[str]) -> pd.DataFrame:
    """
    Load optional decoder results and normalize status columns.

    Parameters
    ----------
    slippage_csv:
        Decoder result CSV path.
    unique_victim_txs:
        Unique victim transaction hashes expected in the analysis.

    Returns
    -------
    pandas.DataFrame
        One row per unique victim tx with decode and finite-slippage flags.

    Notes
    -----
    Missing decoder output is represented explicitly as undecoded rows.  The
    old empty `mev_out/slippage.csv` is never used.

    Examples
    --------
    >>> load_slippage_results(Path("missing.csv"), {"0x1"}).shape[0]
    1
    """
    base = pd.DataFrame({"victim_tx": sorted(unique_victim_txs)})
    if not slippage_csv.exists():
        base["decoder_row_present"] = False
        base["decoded_success"] = False
        base["finite_slippage"] = False
        base["slippage_bps"] = np.nan
        base["router"] = pd.NA
        base["kind"] = pd.NA
        base["decode_error"] = "decoder_output_missing"
        return base

    if slippage_csv.name == "slippage.csv":
        raise ValueError("Refusing to use mev_out/slippage.csv; it is known to be empty/unusable.")

    raw = pd.read_csv(slippage_csv)
    if raw.empty:
        base["decoder_row_present"] = False
        base["decoded_success"] = False
        base["finite_slippage"] = False
        base["slippage_bps"] = np.nan
        base["router"] = pd.NA
        base["kind"] = pd.NA
        base["decode_error"] = "decoder_output_empty"
        return base

    require_columns(raw, ["transactionHash", "error"], label=str(slippage_csv))
    raw["victim_tx"] = raw["transactionHash"].map(normalize_hash)
    raw = raw.drop_duplicates("victim_tx", keep="first").copy()
    if "slippage_bps" not in raw.columns:
        raw["slippage_bps"] = np.nan
    if "router" not in raw.columns:
        raw["router"] = pd.NA
    if "kind" not in raw.columns:
        raw["kind"] = pd.NA
    raw["slippage_bps"] = pd.to_numeric(raw["slippage_bps"], errors="coerce")
    raw["decode_error"] = raw["error"].fillna("").astype(str)
    raw["decoder_row_present"] = True
    raw["decoded_success"] = raw["decode_error"].eq("")
    raw["finite_slippage"] = np.isfinite(raw["slippage_bps"])
    merged = base.merge(
        raw[
            [
                "victim_tx",
                "decoder_row_present",
                "decoded_success",
                "finite_slippage",
                "slippage_bps",
                "router",
                "kind",
                "decode_error",
            ]
        ],
        on="victim_tx",
        how="left",
    )
    merged["decoder_row_present"] = merged["decoder_row_present"].fillna(False).astype(bool)
    merged["decoded_success"] = merged["decoded_success"].fillna(False).astype(bool)
    merged["finite_slippage"] = merged["finite_slippage"].fillna(False).astype(bool)
    merged["decode_error"] = merged["decode_error"].fillna("decoder_row_missing")
    return merged


def compute_event_gamma_fields(df: pd.DataFrame, *, sandwich_grid_n: int) -> pd.DataFrame:
    """
    Compute event-gamma sandwich constraints where decoded slippage exists.

    Parameters
    ----------
    df:
        Event-level slippage coverage dataframe.
    sandwich_grid_n:
        Grid size for `sandwich_profit_star`.

    Returns
    -------
    pandas.DataFrame
        Dataframe with slippage-gamma constraint columns filled when applicable.

    Notes
    -----
    For events with multiple victim transactions, `gamma_event_min` is the most
    restrictive finite victim tolerance.  This is conservative for bundle-level
    sandwich feasibility.

    Examples
    --------
    >>> compute_event_gamma_fields(pd.DataFrame(), sandwich_grid_n=32)  # doctest: +SKIP
    """
    out = df.copy()
    out["eps_max_classic_gamma_event"] = np.nan
    out["eps_max_jit_gamma_event"] = np.nan
    out["sandwich_ceiling_gamma_event"] = np.nan
    out["mixed_slippage_feasible_gamma_event"] = pd.NA

    sandwich_mask = out["strategy"].isin(["Classical", "JIT-Sandwich"]) & np.isfinite(out["gamma_event_min"])
    for idx, row in out.loc[sandwich_mask].iterrows():
        sigma = float(row["sigma_gross"])
        gamma = float(row["gamma_event_min"])
        r = float(row["r"])
        out.at[idx, "eps_max_classic_gamma_event"] = eps_max_under_slippage(sigma, gamma, r)
        _, ceiling = sandwich_profit_star(sigma, r, gamma, grid_n=sandwich_grid_n)
        out.at[idx, "sandwich_ceiling_gamma_event"] = ceiling
        if row["strategy"] == "JIT-Sandwich" and np.isfinite(row["alpha"]):
            alpha = float(row["alpha"])
            eps_max_jit = eps_max_under_slippage_jit(sigma, gamma, r, alpha)
            out.at[idx, "eps_max_jit_gamma_event"] = eps_max_jit
            theta = mixed_theta_self(float(row["eps_gross"]), alpha, sigma, r)
            out.at[idx, "mixed_slippage_feasible_gamma_event"] = bool(
                np.isfinite(theta)
                and theta > 0.0
                and (np.isfinite(eps_max_jit) or np.isinf(eps_max_jit))
                and float(row["eps_gross"]) <= eps_max_jit
            )
    return out


def apply_event_slippage_cache(
    event_level: pd.DataFrame,
    cache_path: Path | None,
    *,
    sandwich_grid_n: int,
) -> pd.DataFrame:
    """Restore decoded event-level slippage fields from an explicit prior cache."""
    if cache_path is None:
        return event_level
    if not cache_path.exists():
        raise FileNotFoundError(f"Event slippage cache not found: {cache_path}")

    cache = pd.read_csv(cache_path, low_memory=False)
    require_columns(
        cache,
        ["bundle_key", "event_any_finite_slippage", "event_all_finite_slippage", "gamma_event_min"],
        label=str(cache_path),
    )
    cache = cache.drop_duplicates("bundle_key", keep="first").copy()
    cache["bundle_key"] = cache["bundle_key"].astype(str)

    restored = event_level.copy()
    restored["bundle_key"] = restored["bundle_key"].astype(str)
    cache_fields = [
        "event_any_finite_slippage",
        "event_all_finite_slippage",
        "gamma_event_min",
        "coverage_decision",
        "mean_slippage_bps",
        "median_slippage_bps",
        "min_slippage_bps",
        "max_slippage_bps",
    ]
    available = [field for field in cache_fields if field in cache.columns]
    cache_keep = cache[["bundle_key", *available]].rename(
        columns={field: f"{field}__cache" for field in available}
    )
    merged = restored.merge(cache_keep, on="bundle_key", how="left", validate="one_to_one")

    cache_gamma = pd.to_numeric(merged.get("gamma_event_min__cache"), errors="coerce")
    has_cache = np.isfinite(cache_gamma)
    for bool_col in ["event_any_finite_slippage", "event_all_finite_slippage"]:
        cache_col = f"{bool_col}__cache"
        if cache_col in merged.columns:
            cache_bool = merged[cache_col].fillna(False).astype(str).str.lower().str.strip().isin(
                ["true", "1", "yes", "y"]
            )
            merged.loc[has_cache, bool_col] = cache_bool.loc[has_cache].to_numpy()
    merged.loc[has_cache, "gamma_event_min"] = cache_gamma.loc[has_cache].to_numpy()

    for bps_col in ["mean_slippage_bps", "median_slippage_bps", "min_slippage_bps", "max_slippage_bps"]:
        cache_col = f"{bps_col}__cache"
        if cache_col in merged.columns:
            values = pd.to_numeric(merged[cache_col], errors="coerce")
        else:
            values = cache_gamma * 10_000.0
        fill_mask = has_cache & np.isfinite(values)
        merged.loc[fill_mask, bps_col] = values.loc[fill_mask].to_numpy()

    any_finite = merged["event_any_finite_slippage"].fillna(False).astype(bool)
    all_finite = merged["event_all_finite_slippage"].fillna(False).astype(bool)
    victim_counts = pd.to_numeric(merged["victim_tx_count"], errors="coerce").fillna(0).astype(int)
    restored_finite_counts = np.where(all_finite, victim_counts, np.where(any_finite, 1, 0))
    count_mask = has_cache & any_finite
    merged.loc[count_mask, "finite_slippage_tx_count"] = restored_finite_counts[count_mask]
    current_decoded = pd.to_numeric(merged.loc[count_mask, "decoded_tx_count"], errors="coerce").fillna(0).astype(int)
    merged.loc[count_mask, "decoded_tx_count"] = np.maximum(current_decoded, restored_finite_counts[count_mask])

    if "coverage_decision__cache" in merged.columns:
        merged.loc[has_cache, "coverage_decision"] = merged.loc[has_cache, "coverage_decision__cache"].fillna(
            merged.loc[has_cache, "coverage_decision"]
        )
    else:
        finite_share = pd.to_numeric(merged["finite_slippage_tx_count"], errors="coerce").fillna(0.0) / victim_counts.replace(0, np.nan)
        merged.loc[has_cache, "coverage_decision"] = [
            slippage_coverage_decision(value) for value in finite_share.loc[has_cache]
        ]

    drop_cols = [column for column in merged.columns if column.endswith("__cache")]
    merged = merged.drop(columns=drop_cols)
    merged = compute_event_gamma_fields(merged, sandwich_grid_n=sandwich_grid_n)
    restored_count = int(has_cache.sum())
    if restored_count:
        print(f"Restored event-level decoded slippage for {restored_count:,} current events from {cache_path}")
    return merged[OUTPUT_COLUMNS].copy()


def build_slippage_event_level(
    victim_links: pd.DataFrame,
    decoder_input: pd.DataFrame,
    slippage_status: pd.DataFrame,
    *,
    sandwich_grid_n: int,
) -> pd.DataFrame:
    """
    Aggregate victim-level decode status to one row per event.

    Parameters
    ----------
    victim_links:
        Victim-link dataframe.
    decoder_input:
        Normalized decoder input rows.
    slippage_status:
        One row per unique victim tx with decoder status.
    sandwich_grid_n:
        Grid size for event-gamma ceiling recalculation.

    Returns
    -------
    pandas.DataFrame
        Event-level slippage coverage and optional event-gamma constraints.

    Notes
    -----
    No realized profits, gas, or bribes are joined here.  The artifact answers a
    separate coverage/constraint question.

    Examples
    --------
    >>> build_slippage_event_level(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), sandwich_grid_n=32)  # doctest: +SKIP
    """
    matched_decoder_txs = set(decoder_input["transactionHash"].astype(str)) if not decoder_input.empty else set()
    links = victim_links.copy()
    links["decoder_input_matched"] = links["victim_tx"].isin(matched_decoder_txs)
    links = links.merge(slippage_status, on="victim_tx", how="left", validate="many_to_one")
    links["decoder_row_present"] = links["decoder_row_present"].fillna(False).astype(bool)
    links["decoded_success"] = links["decoded_success"].fillna(False).astype(bool)
    links["finite_slippage"] = links["finite_slippage"].fillna(False).astype(bool)
    links["slippage_bps"] = pd.to_numeric(links["slippage_bps"], errors="coerce")

    rows: list[dict[str, object]] = []
    for bundle_key, group in links.groupby("bundle_key", sort=False):
        first = group.iloc[0]
        finite_values = group.loc[group["finite_slippage"], "slippage_bps"].astype(float)
        victim_txs = sorted(set(group["victim_tx"].astype(str)))
        finite_share = float(group["finite_slippage"].mean()) if len(group) else 0.0
        rows.append(
            {
                "bundle_key": bundle_key,
                "source_file": first["source_file"],
                "source_row": first["source_row"],
                "strategy": first["strategy"],
                "block_number": first["block_number"],
                "searcher": first["searcher"],
                "victim_tx_count": len(victim_txs),
                "victim_txs": ";".join(victim_txs),
                "decoder_input_matched_tx_count": int(group["decoder_input_matched"].sum()),
                "decoded_tx_count": int(group["decoded_success"].sum()),
                "finite_slippage_tx_count": int(group["finite_slippage"].sum()),
                "event_any_finite_slippage": bool(len(finite_values) > 0),
                "event_all_finite_slippage": bool(len(finite_values) == len(victim_txs) and len(victim_txs) > 0),
                "mean_slippage_bps": finite_values.mean() if len(finite_values) else np.nan,
                "median_slippage_bps": finite_values.median() if len(finite_values) else np.nan,
                "min_slippage_bps": finite_values.min() if len(finite_values) else np.nan,
                "max_slippage_bps": finite_values.max() if len(finite_values) else np.nan,
                "gamma_event_min": finite_values.min() / 10_000.0 if len(finite_values) else np.nan,
                "coverage_decision": slippage_coverage_decision(finite_share),
                "sigma_gross": first["sigma_gross"],
                "eps_gross": first["eps_gross"],
                "attacker_liq_share": first["attacker_liq_share"],
                "alpha": first["alpha"],
                "r": first["r"],
            }
        )
    out = pd.DataFrame(rows)
    out = compute_event_gamma_fields(out, sandwich_grid_n=sandwich_grid_n)
    return out[OUTPUT_COLUMNS].copy()


def summarize_coverage(
    event_level: pd.DataFrame,
    victim_links: pd.DataFrame,
    decoder_input: pd.DataFrame,
    slippage_status: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize slippage coverage by strategy.

    Parameters
    ----------
    event_level:
        Event-level slippage coverage dataframe.
    victim_links:
        Victim-link dataframe.
    decoder_input:
        Normalized decoder input dataframe.
    slippage_status:
        One row per unique victim tx with decoder status.

    Returns
    -------
    pandas.DataFrame
        Coverage summary by strategy.

    Notes
    -----
    Decision thresholds are based on finite unique-victim slippage coverage.

    Examples
    --------
    >>> summarize_coverage(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())  # doctest: +SKIP
    """
    decoder_txs = set(decoder_input["transactionHash"].astype(str)) if not decoder_input.empty else set()
    status = slippage_status.copy()
    if status.empty:
        status = pd.DataFrame(
            columns=["victim_tx", "decoded_success", "finite_slippage"]
        )
    status["victim_tx"] = status["victim_tx"].astype(str)
    link_status = victim_links.merge(status, on="victim_tx", how="left", validate="many_to_one")
    link_status["decoded_success"] = link_status["decoded_success"].fillna(False).astype(bool)
    link_status["finite_slippage"] = link_status["finite_slippage"].fillna(False).astype(bool)
    rows: list[dict[str, object]] = []
    for strategy, group in event_level.groupby("strategy", sort=True):
        links = victim_links.loc[victim_links["strategy"].eq(strategy)]
        strategy_status = link_status.loc[link_status["strategy"].eq(strategy)]
        unique_txs = set(links["victim_tx"].astype(str))
        decoded_unique_txs = set(
            strategy_status.loc[strategy_status["decoded_success"], "victim_tx"].astype(str)
        )
        finite_unique_txs = set(
            strategy_status.loc[strategy_status["finite_slippage"], "victim_tx"].astype(str)
        )
        if not finite_unique_txs and int(group["finite_slippage_tx_count"].sum()) > 0:
            # Event-level restoration caches do not contain one row per decoded
            # victim transaction.  Recover exact txs for all-finite events and a
            # conservative one-tx lower bound for any-finite partial events.
            for _, event_row in group.iterrows():
                raw_txs = event_row.get("victim_txs", "")
                txs = [tx.strip().lower() for tx in str(raw_txs).split(";") if tx.strip()]
                if not txs:
                    txs = parse_tx_list(raw_txs)
                if not txs or not bool(event_row.get("event_any_finite_slippage", False)):
                    continue
                if bool(event_row.get("event_all_finite_slippage", False)):
                    finite_unique_txs.update(txs)
                else:
                    finite_unique_txs.add(txs[0])
            decoded_unique_txs = set(finite_unique_txs)
        # Use event-level finite counts for the event shares; use decoder input
        # for pre-RPC coverage of hash linkage to swap rows.
        finite_unique_coverage = (
            len(finite_unique_txs.intersection(unique_txs)) / len(unique_txs) if unique_txs else np.nan
        )
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "victim_links": len(links),
                "unique_victim_txs": len(unique_txs),
                "decoder_input_matched_unique_txs": len(unique_txs.intersection(decoder_txs)),
                "decoded_unique_txs": len(decoded_unique_txs.intersection(unique_txs)),
                "finite_slippage_unique_txs": len(finite_unique_txs.intersection(unique_txs)),
                "event_any_finite_slippage_share": group["event_any_finite_slippage"].mean(),
                "event_all_finite_slippage_share": group["event_all_finite_slippage"].mean(),
                "finite_unique_tx_coverage": finite_unique_coverage,
                "coverage_decision": slippage_coverage_decision(finite_unique_coverage),
            }
        )
    return pd.DataFrame(rows)[SUMMARY_COLUMNS]


def validate_baseline_gamma(sandwich: pd.DataFrame) -> tuple[float, float]:
    """
    Validate existing baseline slippage envelope columns against `gamma_used`.

    Parameters
    ----------
    sandwich:
        Sandwich tidy dataframe.

    Returns
    -------
    tuple[float, float]
        Maximum absolute errors for `eps_max_classic` and `eps_max_jit`.

    Notes
    -----
    This is a schema/formula sanity check.  It does not use decoded calldata
    slippage and does not create paper figures.

    Examples
    --------
    >>> validate_baseline_gamma(pd.DataFrame())  # doctest: +SKIP
    """
    required = ["sigma_gross", "r", "gamma_used", "eps_max_classic", "eps_max_jit", "attacker_liq_share"]
    require_columns(sandwich, required, label="sandwich baseline gamma")
    gamma = pd.to_numeric(sandwich["gamma_used"], errors="coerce")
    sigma = pd.to_numeric(sandwich["sigma_gross"], errors="coerce")
    r_values = pd.to_numeric(sandwich["r"], errors="coerce")
    alpha = alpha_from_liquidity_share(sandwich["attacker_liq_share"])
    eps_classic = [
        eps_max_under_slippage(s, g, r)
        for s, g, r in zip(sigma, gamma, r_values)
    ]
    eps_jit = [
        eps_max_under_slippage_jit(s, g, r, a)
        for s, g, r, a in zip(sigma, gamma, r_values, alpha)
    ]
    classic_error = np.nanmax(np.abs(np.asarray(eps_classic) - sandwich["eps_max_classic"].astype(float)))
    jit_mask = sandwich["pattern_type"].eq("JIT-Sandwich")
    jit_error = np.nanmax(
        np.abs(np.asarray(eps_jit, dtype=float)[jit_mask.to_numpy()] - sandwich.loc[jit_mask, "eps_max_jit"].astype(float))
    )
    return float(classic_error), float(jit_error)


def validate_slippage_outputs(
    event_level: pd.DataFrame,
    summary: pd.DataFrame,
    decoder_input: pd.DataFrame,
    *,
    expected_counts: dict[str, int],
) -> None:
    """
    Validate slippage coverage outputs.

    Parameters
    ----------
    event_level:
        Event-level slippage coverage dataframe.
    summary:
        Strategy-level coverage summary.
    decoder_input:
        Normalized decoder input dataframe.
    expected_counts:
        Expected row counts by strategy from source inputs.

    Returns
    -------
    None
        Raises `ValueError` if validation fails.

    Notes
    -----
    This enforces that Point 4 does not use realized profit, gas, net profit, or
    bribe fields.

    Examples
    --------
    >>> validate_slippage_outputs(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), expected_counts={})  # doctest: +SKIP
    """
    require_columns(event_level, OUTPUT_COLUMNS, label="slippage event-level")
    require_columns(summary, SUMMARY_COLUMNS, label="slippage summary")
    observed_counts = event_level["strategy"].value_counts().to_dict()
    if observed_counts != expected_counts:
        raise ValueError(
            f"Unexpected strategy counts. Observed {observed_counts}, expected {expected_counts}."
        )
    if event_level["bundle_key"].duplicated().any():
        duplicates = event_level.loc[event_level["bundle_key"].duplicated(), "bundle_key"].head().tolist()
        raise ValueError(f"Duplicate bundle keys in slippage event-level output: {duplicates}")

    forbidden_terms = ("profit_token0", "profit_per_x0", "gas", "bribe", "net_profit", "realized")
    forbidden_columns = [
        column for column in event_level.columns if any(term in column.lower() for term in forbidden_terms)
    ]
    if forbidden_columns:
        raise ValueError(
            "Slippage output contains forbidden realized/gas/bribe columns: "
            + ", ".join(forbidden_columns)
        )

    if not decoder_input.empty:
        if not decoder_input["eventType"].isin(["swap_x2y", "swap_y2x"]).all():
            raise ValueError("Decoder input contains non-normalized eventType values.")
        if decoder_input["transactionHash"].duplicated().any():
            raise ValueError("Decoder input must be unique by transactionHash.")

    gamma = pd.to_numeric(event_level["gamma_event_min"], errors="coerce")
    finite_gamma = gamma.notna()
    if finite_gamma.any() and not gamma.loc[finite_gamma].ge(0.0).all():
        raise ValueError("Decoded gamma values must be non-negative.")


def main() -> None:
    """
    Run the slippage coverage analysis.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes decoder input, event-level coverage, and coverage summary files.

    Notes
    -----
    If no decoder output is available, the event-level CSV is still useful as a
    coverage artifact and all empirical slippage fields remain missing.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    """
    args = parse_args()
    if args.slippage_csv.name == "slippage.csv":
        raise ValueError("Do not use mev_out/slippage.csv; it is empty/unusable for this analysis.")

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

    victim_links = build_victim_hash_frame(
        jit,
        sandwich,
        reverse,
        jit_path=jit_path,
        sandwich_path=sandwich_path,
        reverse_path=reverse_path,
    )
    unique_victim_txs = set(victim_links["victim_tx"].astype(str))
    swap_rows = load_matching_swap_rows(args.event_csv, unique_victim_txs, chunksize=args.chunksize)
    decoder_input = write_decoder_input(victim_links, swap_rows, args.decoder_input_out)
    run_decoder_if_requested(args.decoder_input_out, args.slippage_csv, run_decoder=args.run_decoder)
    slippage_status = load_slippage_results(args.slippage_csv, unique_victim_txs)

    event_level = build_slippage_event_level(
        victim_links,
        decoder_input,
        slippage_status,
        sandwich_grid_n=args.sandwich_grid_n,
    )
    event_level = apply_event_slippage_cache(
        event_level,
        args.event_slippage_cache,
        sandwich_grid_n=args.sandwich_grid_n,
    )
    summary = summarize_coverage(event_level, victim_links, decoder_input, slippage_status)
    expected_counts = {
        "Classical": int(sandwich["pattern_type"].eq("Classical").sum()),
        "JIT-Sandwich": int(sandwich["pattern_type"].eq("JIT-Sandwich").sum()),
        "Pure JIT": int(jit["pattern_type"].eq("Pure JIT").sum()),
        "ReverseBackrun": len(filter_reverse_backrun_profit_sample(reverse)),
    }
    validate_slippage_outputs(
        event_level,
        summary,
        decoder_input,
        expected_counts=expected_counts,
    )
    classic_error, jit_error = validate_baseline_gamma(sandwich)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    event_level.to_csv(args.out, index=False)
    summary.to_csv(args.coverage_summary_out, index=False)

    print(f"Wrote {len(decoder_input):,} decoder input rows to {args.decoder_input_out}")
    print(f"Wrote {len(event_level):,} slippage event-level rows to {args.out}")
    print(f"Wrote coverage summary to {args.coverage_summary_out}")
    print(summary.to_string(index=False))
    print(
        "Baseline gamma validation max abs errors: "
        f"eps_max_classic={classic_error:.3e}, eps_max_jit={jit_error:.3e}"
    )
    if not args.slippage_csv.exists():
        if args.event_slippage_cache is not None:
            print(
                "Transaction-level decoder output not found; restored previously decoded "
                "event-level slippage fields from the explicit cache above. Rerun with "
                "--run-decoder to rebuild mev_out/section3_victim_slippage.csv from RPC."
            )
        else:
            print(
                "Decoder output not found; empirical slippage values were not used. "
                "Rerun with --run-decoder to populate them; MEV_RPC_URLS/WEB3_PROVIDER_URI "
                "or the shared public RPC defaults will be used."
            )


if __name__ == "__main__":
    main()
