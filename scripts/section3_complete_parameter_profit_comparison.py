#!/usr/bin/env python3
"""
Build Section 3 complete-parameter profit diagnostics.

The gross event-level comparison can be computed for all detected MEV events
from observed bundle parameters.  Decoded calldata slippage is available only
for a subset of victim transactions, however.  This script joins the gross
comparison with slippage coverage, marks events with complete victim-slippage
parameters, and computes a decoded-slippage-aware theoretical ceiling for that
complete subset.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR
from mev_pipeline.theory import (
    eps_max_under_slippage,
    eps_max_under_slippage_jit,
    jit_profit_normalized,
    mixed_profit_normalized,
    sandwich_profit_star,
)

OUTPUT_COLUMNS = [
    "bundle_key",
    "strategy",
    "block_number",
    "searcher",
    "complete_parameters",
    "non_complete_reason",
    "gamma_feasible_observed_params",
    "event_any_finite_slippage",
    "event_all_finite_slippage",
    "gamma_event_min",
    "coverage_decision",
    "sigma_gross",
    "eps_gross",
    "alpha",
    "r",
    "realized_profit_per_x0",
    "point_theory_profit_per_x0",
    "gamma_ceiling_profit_per_x0",
    "residual_point_per_x0",
    "abs_residual_point_per_x0",
    "residual_gamma_ceiling_per_x0",
    "abs_residual_gamma_ceiling_per_x0",
    "same_sign_point",
    "same_sign_gamma_ceiling",
    "eps_max_classic_gamma_event",
    "eps_max_jit_gamma_event",
    "sandwich_ceiling_gamma_event",
]

SUMMARY_COLUMNS = [
    "strategy",
    "n_events",
    "n_point_comparable",
    "n_complete_parameters",
    "complete_parameter_share",
    "n_gamma_feasible_observed",
    "gamma_feasible_share_complete",
    "corr_point_all",
    "corr_point_complete",
    "corr_gamma_ceiling_complete",
    "median_abs_residual_point_complete",
    "median_abs_residual_gamma_ceiling_complete",
]


class CompleteParameterError(ValueError):
    """Raised when complete-parameter diagnostics fail validation."""


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Join gross event-level profits with decoded slippage diagnostics."
    )
    parser.add_argument(
        "--event-level",
        type=Path,
        default=MEV_OUT_DIR / "section3_event_level_theory_vs_realized.csv",
        help="Gross event-level theory-vs-realized CSV.",
    )
    parser.add_argument(
        "--slippage-event",
        type=Path,
        default=MEV_OUT_DIR / "section3_slippage_event_level.csv",
        help="Event-level slippage coverage CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_profit_comparison.csv",
        help="Output event-level complete-parameter comparison CSV.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_profit_summary.csv",
        help="Output strategy summary CSV.",
    )
    parser.add_argument(
        "--mixed-grid-n",
        type=int,
        default=256,
        help="Grid size for fixed-alpha mixed-bundle gamma-aware ceilings.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], *, label: str) -> None:
    """Validate that a dataframe contains required columns."""
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise CompleteParameterError(
            f"{label} is missing required columns: {', '.join(missing)}"
        )


def numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric copy of a column, coercing invalid values to NaN."""
    return pd.to_numeric(df[column], errors="coerce")


def boolean_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Parse a boolean-like column robustly."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    values = df[column]
    if values.dtype == bool:
        return values.fillna(False)
    text = values.fillna(False).astype(str).str.lower().str.strip()
    return text.isin(["true", "1", "yes", "y"])


def fixed_alpha_mixed_gamma_ceiling(
    sigma: float,
    r: float,
    gamma: float,
    alpha: float,
    *,
    grid_n: int,
) -> float:
    """
    Maximize the mixed JIT+sandwich value over epsilon at observed alpha.

    The returned value includes the pure-JIT fallback at the same observed alpha,
    matching the paper's rational bundle convention.
    """
    jit_value = jit_profit_normalized(alpha, sigma, r)
    if not all(np.isfinite(v) for v in [sigma, r, gamma, alpha, jit_value]):
        return float("nan")
    eps_max = eps_max_under_slippage_jit(sigma, gamma, r, alpha)
    candidates = [jit_value]
    if np.isinf(eps_max):
        eps_max = max(1.0, abs(sigma), 1e-9)
        for _ in range(80):
            value = mixed_profit_normalized(eps_max, alpha, sigma, r)
            if np.isfinite(value) and value <= jit_value:
                break
            eps_max *= 2.0
    if np.isfinite(eps_max) and eps_max > 0.0:
        grid = np.linspace(0.0, eps_max, int(max(2, grid_n)))
        values: list[tuple[float, float]] = []
        for eps in grid:
            value = mixed_profit_normalized(float(eps), alpha, sigma, r)
            if np.isfinite(value):
                candidates.append(float(value))
                values.append((float(eps), float(value)))
        if values:
            best_eps, _ = max(values, key=lambda item: item[1])
            lo = max(0.0, best_eps - eps_max / max(1, grid_n - 1))
            hi = min(eps_max, best_eps + eps_max / max(1, grid_n - 1))
            for _ in range(80):
                left = lo + (hi - lo) / 3.0
                right = hi - (hi - lo) / 3.0
                left_value = mixed_profit_normalized(left, alpha, sigma, r)
                right_value = mixed_profit_normalized(right, alpha, sigma, r)
                left_value = left_value if np.isfinite(left_value) else -math.inf
                right_value = right_value if np.isfinite(right_value) else -math.inf
                if left_value < right_value:
                    lo = left
                else:
                    hi = right
            refined = mixed_profit_normalized(0.5 * (lo + hi), alpha, sigma, r)
            if np.isfinite(refined):
                candidates.append(float(refined))
    return max(candidates) if candidates else float("nan")


def gamma_ceiling_for_row(row: pd.Series, *, mixed_grid_n: int) -> float:
    """Compute the decoded-slippage-aware theoretical ceiling for one event."""
    if not bool(row["complete_parameters"]):
        return float("nan")
    strategy = str(row["strategy"])
    sigma = float(row["sigma_gross"])
    r = float(row["r"])
    gamma = float(row["gamma_event_min"])
    alpha = float(row["alpha"]) if np.isfinite(row["alpha"]) else float("nan")

    if strategy == "Pure JIT":
        return jit_profit_normalized(alpha, sigma, r)
    if strategy == "Classical":
        existing = row.get("sandwich_ceiling_gamma_event", np.nan)
        if np.isfinite(existing):
            return float(existing)
        _, ceiling = sandwich_profit_star(sigma, r, gamma, grid_n=mixed_grid_n)
        return ceiling
    if strategy == "JIT-Sandwich":
        return fixed_alpha_mixed_gamma_ceiling(
            sigma,
            r,
            gamma,
            alpha,
            grid_n=mixed_grid_n,
        )
    if strategy == "ReverseBackrun":
        return float(row["point_theory_profit_per_x0"])
    return float("nan")


def non_complete_reasons(row: pd.Series) -> str:
    """Describe which parameters prevent a row from entering the complete subset."""
    reasons: list[str] = []
    strategy = str(row["strategy"])
    if not bool(row["point_comparable"]):
        reasons.append("not_point_comparable")
    if not bool(row["event_all_finite_slippage"]):
        reasons.append("missing_finite_slippage_for_all_victims")
    if not np.isfinite(row["gamma_event_min"]):
        reasons.append("missing_gamma")
    if strategy in {"Pure JIT", "JIT-Sandwich"} and not np.isfinite(row["alpha"]):
        reasons.append("missing_alpha")
    if strategy in {"Classical", "JIT-Sandwich"} and not np.isfinite(row["eps_gross"]):
        reasons.append("missing_epsilon")
    if not np.isfinite(row["realized_profit_per_x0"]):
        reasons.append("missing_realized_profit")
    if not np.isfinite(row["point_theory_profit_per_x0"]):
        reasons.append("missing_point_theory")
    return ";".join(reasons)


def observed_gamma_feasible(row: pd.Series) -> object:
    """Check whether observed attacker parameters satisfy decoded slippage caps."""
    if not bool(row["complete_parameters"]):
        return pd.NA
    strategy = str(row["strategy"])
    if strategy in {"Pure JIT", "ReverseBackrun"}:
        return True
    eps = float(row["eps_gross"])
    if strategy == "Classical":
        cap = float(row["eps_max_classic_gamma_event"])
        tol = 1e-12 * max(1.0, abs(cap) if np.isfinite(cap) else 1.0)
        return bool((np.isfinite(cap) or np.isinf(cap)) and eps <= cap + tol)
    if strategy == "JIT-Sandwich":
        cap = float(row["eps_max_jit_gamma_event"])
        tol = 1e-12 * max(1.0, abs(cap) if np.isfinite(cap) else 1.0)
        return bool((np.isfinite(cap) or np.isinf(cap)) and eps <= cap + tol)
    return pd.NA


def build_complete_parameter_comparison(
    event_level: pd.DataFrame,
    slippage_event: pd.DataFrame,
    *,
    mixed_grid_n: int,
) -> pd.DataFrame:
    """Join gross and slippage outputs and compute complete-parameter fields."""
    require_columns(
        event_level,
        [
            "bundle_key",
            "strategy",
            "block_number",
            "searcher",
            "comparable",
            "sigma_gross",
            "eps_gross",
            "alpha",
            "r",
            "realized_profit_per_x0",
            "theory_profit_per_x0",
        ],
        label="event-level gross comparison",
    )
    require_columns(
        slippage_event,
        [
            "bundle_key",
            "event_any_finite_slippage",
            "event_all_finite_slippage",
            "gamma_event_min",
            "coverage_decision",
            "eps_max_classic_gamma_event",
            "eps_max_jit_gamma_event",
            "sandwich_ceiling_gamma_event",
        ],
        label="event-level slippage coverage",
    )
    if event_level["bundle_key"].duplicated().any():
        raise CompleteParameterError("Duplicate bundle_key values in event-level input.")
    if slippage_event["bundle_key"].duplicated().any():
        raise CompleteParameterError("Duplicate bundle_key values in slippage input.")

    left = event_level.copy()
    left = left.rename(columns={"theory_profit_per_x0": "point_theory_profit_per_x0"})
    keep_slippage = [
        "bundle_key",
        "event_any_finite_slippage",
        "event_all_finite_slippage",
        "gamma_event_min",
        "coverage_decision",
        "eps_max_classic_gamma_event",
        "eps_max_jit_gamma_event",
        "sandwich_ceiling_gamma_event",
    ]
    merged = left.merge(slippage_event[keep_slippage], on="bundle_key", how="left", validate="one_to_one")

    merged["point_comparable"] = boolean_series(merged, "comparable")
    merged["event_any_finite_slippage"] = boolean_series(merged, "event_any_finite_slippage")
    merged["event_all_finite_slippage"] = boolean_series(merged, "event_all_finite_slippage")
    for column in [
        "sigma_gross",
        "eps_gross",
        "alpha",
        "r",
        "realized_profit_per_x0",
        "point_theory_profit_per_x0",
        "gamma_event_min",
        "eps_max_classic_gamma_event",
        "eps_max_jit_gamma_event",
        "sandwich_ceiling_gamma_event",
    ]:
        merged[column] = numeric(merged, column)

    base_complete = (
        merged["point_comparable"]
        & merged["event_all_finite_slippage"]
        & np.isfinite(merged["gamma_event_min"])
        & np.isfinite(merged["realized_profit_per_x0"])
        & np.isfinite(merged["point_theory_profit_per_x0"])
        & np.isfinite(merged["sigma_gross"])
        & np.isfinite(merged["r"])
    )
    strategy = merged["strategy"].astype(str)
    needs_alpha = strategy.isin(["Pure JIT", "JIT-Sandwich"])
    needs_eps = strategy.isin(["Classical", "JIT-Sandwich"])
    merged["complete_parameters"] = (
        base_complete
        & (~needs_alpha | np.isfinite(merged["alpha"]))
        & (~needs_eps | np.isfinite(merged["eps_gross"]))
    )
    merged["non_complete_reason"] = [
        "" if complete else non_complete_reasons(row)
        for complete, (_, row) in zip(merged["complete_parameters"], merged.iterrows())
    ]
    merged["gamma_feasible_observed_params"] = [
        observed_gamma_feasible(row) for _, row in merged.iterrows()
    ]
    merged["gamma_ceiling_profit_per_x0"] = [
        gamma_ceiling_for_row(row, mixed_grid_n=mixed_grid_n) for _, row in merged.iterrows()
    ]

    merged["residual_point_per_x0"] = np.where(
        merged["point_comparable"],
        merged["realized_profit_per_x0"] - merged["point_theory_profit_per_x0"],
        np.nan,
    )
    merged["abs_residual_point_per_x0"] = np.abs(merged["residual_point_per_x0"])
    merged["residual_gamma_ceiling_per_x0"] = np.where(
        merged["complete_parameters"],
        merged["realized_profit_per_x0"] - merged["gamma_ceiling_profit_per_x0"],
        np.nan,
    )
    merged["abs_residual_gamma_ceiling_per_x0"] = np.abs(
        merged["residual_gamma_ceiling_per_x0"]
    )
    merged["same_sign_point"] = np.where(
        merged["point_comparable"],
        np.sign(merged["realized_profit_per_x0"])
        == np.sign(merged["point_theory_profit_per_x0"]),
        False,
    )
    merged["same_sign_gamma_ceiling"] = np.where(
        merged["complete_parameters"],
        np.sign(merged["realized_profit_per_x0"])
        == np.sign(merged["gamma_ceiling_profit_per_x0"]),
        False,
    )
    return merged[OUTPUT_COLUMNS].copy()


def finite_corr(df: pd.DataFrame, x_col: str, y_col: str) -> float:
    """Correlation for finite pairs, or NaN when fewer than two pairs exist."""
    pairs = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    pairs = pairs.loc[np.isfinite(pairs[x_col]) & np.isfinite(pairs[y_col])]
    if len(pairs) < 2:
        return float("nan")
    return float(pairs[x_col].corr(pairs[y_col]))


def summarize(output: pd.DataFrame) -> pd.DataFrame:
    """Summarize complete-parameter diagnostics by strategy."""
    rows: list[dict[str, object]] = []
    for strategy, group in output.groupby("strategy", sort=True):
        point = group.loc[np.isfinite(group["point_theory_profit_per_x0"])]
        complete = group.loc[group["complete_parameters"].astype(bool)].copy()
        feasible = complete["gamma_feasible_observed_params"].astype(bool) if len(complete) else pd.Series(dtype=bool)
        rows.append(
            {
                "strategy": strategy,
                "n_events": len(group),
                "n_point_comparable": len(point),
                "n_complete_parameters": len(complete),
                "complete_parameter_share": len(complete) / len(group) if len(group) else math.nan,
                "n_gamma_feasible_observed": int(feasible.sum()) if len(complete) else 0,
                "gamma_feasible_share_complete": float(feasible.mean()) if len(complete) else math.nan,
                "corr_point_all": finite_corr(group, "point_theory_profit_per_x0", "realized_profit_per_x0"),
                "corr_point_complete": finite_corr(complete, "point_theory_profit_per_x0", "realized_profit_per_x0"),
                "corr_gamma_ceiling_complete": finite_corr(
                    complete,
                    "gamma_ceiling_profit_per_x0",
                    "realized_profit_per_x0",
                ),
                "median_abs_residual_point_complete": complete["abs_residual_point_per_x0"].median(),
                "median_abs_residual_gamma_ceiling_complete": complete[
                    "abs_residual_gamma_ceiling_per_x0"
                ].median(),
            }
        )
    return pd.DataFrame(rows)[SUMMARY_COLUMNS]


def validate_output(output: pd.DataFrame, summary: pd.DataFrame, expected_rows: int) -> None:
    """Validate event-level and summary outputs."""
    require_columns(output, OUTPUT_COLUMNS, label="complete-parameter output")
    require_columns(summary, SUMMARY_COLUMNS, label="complete-parameter summary")
    if len(output) != expected_rows:
        raise CompleteParameterError(f"Expected {expected_rows} rows, observed {len(output)}.")
    if output["bundle_key"].duplicated().any():
        raise CompleteParameterError("Duplicate bundle_key values in output.")
    complete = output.loc[output["complete_parameters"].astype(bool)]
    if not np.isfinite(complete["gamma_event_min"]).all():
        raise CompleteParameterError("Complete rows must have finite gamma_event_min.")
    if not np.isfinite(complete["gamma_ceiling_profit_per_x0"]).all():
        raise CompleteParameterError("Complete rows must have finite gamma-aware ceilings.")
    if complete.empty:
        raise CompleteParameterError("No complete-parameter rows were produced.")


def main() -> None:
    """Run the complete-parameter diagnostic build."""
    args = parse_args()
    event_level = pd.read_csv(args.event_level)
    slippage_event = pd.read_csv(args.slippage_event, low_memory=False)
    output = build_complete_parameter_comparison(
        event_level,
        slippage_event,
        mixed_grid_n=args.mixed_grid_n,
    )
    summary = summarize(output)
    validate_output(output, summary, expected_rows=len(event_level))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, lineterminator="\n")
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_out, index=False, lineterminator="\n")

    print(f"Wrote {len(output):,} complete-parameter comparison rows to {args.out}")
    print(f"Wrote strategy summary to {args.summary_out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
