#!/usr/bin/env python3
"""
Build Section 3 complete-parameter, gas-adjusted profit diagnostics.

This artifact intersects the decoded-slippage complete-parameter sample with
rows that have observed gas costs. It subtracts the same realized gas cost from
realized gross profit, observed-parameter theory, and decoded-slippage-aware
ceilings. Bribes, off-chain hedging, and builder payments are intentionally not
estimated.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR

OUTPUT_COLUMNS = [
    "bundle_key",
    "strategy",
    "block_number",
    "searcher",
    "complete_parameters",
    "complete_gas",
    "complete_slippage_gas",
    "gamma_event_min",
    "finite_effective_gamma",
    "gamma_feasible_observed_params",
    "gas_cost_per_x0",
    "realized_gross_per_x0",
    "point_theory_gross_per_x0",
    "gamma_ceiling_gross_per_x0",
    "realized_net_per_x0",
    "point_theory_net_per_x0",
    "gamma_ceiling_net_per_x0",
    "residual_point_net_per_x0",
    "abs_residual_point_net_per_x0",
    "residual_gamma_net_per_x0",
    "abs_residual_gamma_net_per_x0",
    "same_sign_point_net",
    "same_sign_gamma_net",
    "realized_net_positive",
    "point_theory_net_positive",
    "gamma_ceiling_net_positive",
    "realized_net_le_gamma_ceiling_net",
]

SUMMARY_COLUMNS = [
    "strategy",
    "n_events",
    "n_complete_parameters",
    "n_complete_gas",
    "n_complete_slippage_gas",
    "complete_slippage_gas_share",
    "n_finite_effective_gamma",
    "n_gamma_eq_one",
    "corr_point_net_complete",
    "corr_gamma_net_complete",
    "corr_gamma_net_finite_effective_gamma",
    "same_sign_point_net_share",
    "same_sign_gamma_net_share",
    "realized_net_positive_share",
    "point_theory_net_positive_share",
    "gamma_ceiling_net_positive_share",
    "realized_le_gamma_ceiling_share",
    "median_realized_gross_per_x0",
    "median_gas_cost_per_x0",
    "median_realized_net_per_x0",
    "median_point_theory_net_per_x0",
    "median_gamma_ceiling_net_per_x0",
    "median_abs_residual_point_net_per_x0",
    "median_abs_residual_gamma_net_per_x0",
]


class CompleteNetProfitError(ValueError):
    """Raised when complete-parameter net-profit diagnostics fail validation."""


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Join complete-parameter slippage diagnostics with observed gas costs."
    )
    parser.add_argument(
        "--complete-comparison",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_profit_comparison.csv",
        help="Complete-parameter gross profit comparison CSV.",
    )
    parser.add_argument(
        "--gas",
        type=Path,
        default=MEV_OUT_DIR / "section3_net_profit_after_gas.csv",
        help="Gas-only net profit CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_net_profit.csv",
        help="Output event-level complete-parameter, gas-adjusted CSV.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_net_profit_summary.csv",
        help="Output strategy summary CSV.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], *, label: str) -> None:
    """Validate that a dataframe contains required columns."""
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise CompleteNetProfitError(
            f"{label} is missing required columns: {', '.join(missing)}"
        )


def boolean_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Parse a boolean-like column robustly."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    values = df[column]
    if values.dtype == bool:
        return values.fillna(False)
    text = values.astype("string").fillna("false").str.lower().str.strip()
    return text.isin(["true", "1", "yes", "y"])


def numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric copy of a column, coercing invalid values to NaN."""
    return pd.to_numeric(df[column], errors="coerce")


def finite_corr(df: pd.DataFrame, x_col: str, y_col: str) -> float:
    """Correlation for finite pairs, or NaN when fewer than two pairs exist."""
    pairs = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    pairs = pairs.loc[np.isfinite(pairs[x_col]) & np.isfinite(pairs[y_col])]
    if len(pairs) < 2:
        return float("nan")
    return float(pairs[x_col].corr(pairs[y_col]))


def build_complete_parameter_net_profit(
    complete: pd.DataFrame,
    gas: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join complete-parameter slippage diagnostics with observed gas costs.

    Parameters
    ----------
    complete:
        Output of ``section3_complete_parameter_profit_comparison.py``.
    gas:
        Output of ``section3_net_profit_after_gas.py``.

    Returns
    -------
    pandas.DataFrame
        One row per event with gross and gas-adjusted realized/theory fields.

    Notes
    -----
    The row-level gas cost is subtracted from both realized and theoretical
    gross quantities. Therefore net residual magnitudes equal gross residuals;
    the new information is net sign, gas-adjusted viability, and the intersection
    of complete decoded slippage with complete gas data.
    """
    require_columns(
        complete,
        [
            "bundle_key",
            "strategy",
            "block_number",
            "searcher",
            "complete_parameters",
            "gamma_event_min",
            "gamma_feasible_observed_params",
            "realized_profit_per_x0",
            "point_theory_profit_per_x0",
            "gamma_ceiling_profit_per_x0",
        ],
        label="complete-parameter comparison",
    )
    require_columns(
        gas,
        [
            "bundle_key",
            "complete_gas",
            "gas_cost_per_x0",
        ],
        label="gas-only net profit",
    )
    if complete["bundle_key"].duplicated().any():
        raise CompleteNetProfitError("Duplicate bundle_key values in complete comparison input.")
    if gas["bundle_key"].duplicated().any():
        raise CompleteNetProfitError("Duplicate bundle_key values in gas input.")

    gas_keep = ["bundle_key", "complete_gas", "gas_cost_per_x0"]
    merged = complete.merge(gas[gas_keep], on="bundle_key", how="left", validate="one_to_one")

    merged["complete_parameters"] = boolean_series(merged, "complete_parameters")
    merged["complete_gas"] = boolean_series(merged, "complete_gas")
    merged["gamma_feasible_observed_params"] = boolean_series(
        merged, "gamma_feasible_observed_params"
    )
    for column in [
        "gamma_event_min",
        "gas_cost_per_x0",
        "realized_profit_per_x0",
        "point_theory_profit_per_x0",
        "gamma_ceiling_profit_per_x0",
    ]:
        merged[column] = numeric(merged, column)

    complete_gas = merged["complete_gas"] & np.isfinite(merged["gas_cost_per_x0"])
    merged["complete_gas"] = complete_gas
    merged["complete_slippage_gas"] = merged["complete_parameters"] & complete_gas
    merged["finite_effective_gamma"] = (
        np.isfinite(merged["gamma_event_min"]) & merged["gamma_event_min"].lt(1.0)
    )

    merged["realized_gross_per_x0"] = merged["realized_profit_per_x0"]
    merged["point_theory_gross_per_x0"] = merged["point_theory_profit_per_x0"]
    merged["gamma_ceiling_gross_per_x0"] = merged["gamma_ceiling_profit_per_x0"]

    for source, target in [
        ("realized_gross_per_x0", "realized_net_per_x0"),
        ("point_theory_gross_per_x0", "point_theory_net_per_x0"),
        ("gamma_ceiling_gross_per_x0", "gamma_ceiling_net_per_x0"),
    ]:
        merged[target] = np.where(
            merged["complete_slippage_gas"],
            merged[source] - merged["gas_cost_per_x0"],
            np.nan,
        )

    merged["residual_point_net_per_x0"] = (
        merged["realized_net_per_x0"] - merged["point_theory_net_per_x0"]
    )
    merged["abs_residual_point_net_per_x0"] = np.abs(merged["residual_point_net_per_x0"])
    merged["residual_gamma_net_per_x0"] = (
        merged["realized_net_per_x0"] - merged["gamma_ceiling_net_per_x0"]
    )
    merged["abs_residual_gamma_net_per_x0"] = np.abs(merged["residual_gamma_net_per_x0"])

    merged["same_sign_point_net"] = np.where(
        merged["complete_slippage_gas"],
        np.sign(merged["realized_net_per_x0"]) == np.sign(merged["point_theory_net_per_x0"]),
        False,
    )
    merged["same_sign_gamma_net"] = np.where(
        merged["complete_slippage_gas"],
        np.sign(merged["realized_net_per_x0"]) == np.sign(merged["gamma_ceiling_net_per_x0"]),
        False,
    )
    merged["realized_net_positive"] = np.where(
        merged["complete_slippage_gas"], merged["realized_net_per_x0"].gt(0.0), False
    )
    merged["point_theory_net_positive"] = np.where(
        merged["complete_slippage_gas"], merged["point_theory_net_per_x0"].gt(0.0), False
    )
    merged["gamma_ceiling_net_positive"] = np.where(
        merged["complete_slippage_gas"], merged["gamma_ceiling_net_per_x0"].gt(0.0), False
    )
    merged["realized_net_le_gamma_ceiling_net"] = np.where(
        merged["complete_slippage_gas"],
        merged["realized_net_per_x0"] <= merged["gamma_ceiling_net_per_x0"] + 1e-18,
        False,
    )
    return merged[OUTPUT_COLUMNS].copy()


def summarize(output: pd.DataFrame) -> pd.DataFrame:
    """Summarize complete-parameter net-profit diagnostics by strategy."""
    rows: list[dict[str, object]] = []
    for strategy, group in output.groupby("strategy", sort=True):
        complete = group.loc[group["complete_slippage_gas"].astype(bool)].copy()
        finite_gamma = complete.loc[complete["finite_effective_gamma"].astype(bool)]
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "n_complete_parameters": int(group["complete_parameters"].astype(bool).sum()),
                "n_complete_gas": int(group["complete_gas"].astype(bool).sum()),
                "n_complete_slippage_gas": len(complete),
                "complete_slippage_gas_share": len(complete) / len(group) if len(group) else math.nan,
                "n_finite_effective_gamma": len(finite_gamma),
                "n_gamma_eq_one": int(np.isclose(complete["gamma_event_min"], 1.0).sum()),
                "corr_point_net_complete": finite_corr(
                    complete, "point_theory_net_per_x0", "realized_net_per_x0"
                ),
                "corr_gamma_net_complete": finite_corr(
                    complete, "gamma_ceiling_net_per_x0", "realized_net_per_x0"
                ),
                "corr_gamma_net_finite_effective_gamma": finite_corr(
                    finite_gamma, "gamma_ceiling_net_per_x0", "realized_net_per_x0"
                ),
                "same_sign_point_net_share": complete["same_sign_point_net"].mean()
                if len(complete)
                else math.nan,
                "same_sign_gamma_net_share": complete["same_sign_gamma_net"].mean()
                if len(complete)
                else math.nan,
                "realized_net_positive_share": complete["realized_net_positive"].mean()
                if len(complete)
                else math.nan,
                "point_theory_net_positive_share": complete["point_theory_net_positive"].mean()
                if len(complete)
                else math.nan,
                "gamma_ceiling_net_positive_share": complete["gamma_ceiling_net_positive"].mean()
                if len(complete)
                else math.nan,
                "realized_le_gamma_ceiling_share": complete[
                    "realized_net_le_gamma_ceiling_net"
                ].mean()
                if len(complete)
                else math.nan,
                "median_realized_gross_per_x0": complete["realized_gross_per_x0"].median(),
                "median_gas_cost_per_x0": complete["gas_cost_per_x0"].median(),
                "median_realized_net_per_x0": complete["realized_net_per_x0"].median(),
                "median_point_theory_net_per_x0": complete["point_theory_net_per_x0"].median(),
                "median_gamma_ceiling_net_per_x0": complete["gamma_ceiling_net_per_x0"].median(),
                "median_abs_residual_point_net_per_x0": complete[
                    "abs_residual_point_net_per_x0"
                ].median(),
                "median_abs_residual_gamma_net_per_x0": complete[
                    "abs_residual_gamma_net_per_x0"
                ].median(),
            }
        )
    return pd.DataFrame(rows)[SUMMARY_COLUMNS]


def validate_output(output: pd.DataFrame, summary: pd.DataFrame, expected_rows: int) -> None:
    """Validate complete-parameter net-profit outputs."""
    require_columns(output, OUTPUT_COLUMNS, label="complete-parameter net output")
    require_columns(summary, SUMMARY_COLUMNS, label="complete-parameter net summary")
    if len(output) != expected_rows:
        raise CompleteNetProfitError(f"Expected {expected_rows} rows, observed {len(output)}.")
    if output["bundle_key"].duplicated().any():
        raise CompleteNetProfitError("Duplicate bundle_key values in output.")
    complete = output.loc[output["complete_slippage_gas"].astype(bool)].copy()
    if complete.empty:
        raise CompleteNetProfitError("No rows have both complete slippage parameters and complete gas.")
    for column in [
        "gas_cost_per_x0",
        "realized_net_per_x0",
        "point_theory_net_per_x0",
        "gamma_ceiling_net_per_x0",
    ]:
        if not np.isfinite(complete[column]).all():
            raise CompleteNetProfitError(f"Complete rows must have finite {column}.")
    if not complete["gas_cost_per_x0"].ge(0.0).all():
        raise CompleteNetProfitError("Complete rows must have non-negative gas costs.")
    if not np.allclose(
        complete["realized_net_per_x0"],
        complete["realized_gross_per_x0"] - complete["gas_cost_per_x0"],
        rtol=1e-12,
        atol=1e-18,
    ):
        raise CompleteNetProfitError("Realized net does not equal realized gross minus gas.")
    if not np.allclose(
        complete["gamma_ceiling_net_per_x0"],
        complete["gamma_ceiling_gross_per_x0"] - complete["gas_cost_per_x0"],
        rtol=1e-12,
        atol=1e-18,
    ):
        raise CompleteNetProfitError("Gamma-aware net does not equal gamma-aware gross minus gas.")


def main() -> None:
    """Run the complete-parameter net-profit diagnostic build."""
    args = parse_args()
    complete = pd.read_csv(args.complete_comparison)
    gas = pd.read_csv(args.gas, low_memory=False)
    output = build_complete_parameter_net_profit(complete, gas)
    summary = summarize(output)
    validate_output(output, summary, expected_rows=len(complete))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, lineterminator="\n")
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_out, index=False, lineterminator="\n")

    print(f"Wrote {len(output):,} complete-parameter net-profit rows to {args.out}")
    print(f"Wrote strategy summary to {args.summary_out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
