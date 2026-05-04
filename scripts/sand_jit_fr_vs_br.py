#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JIT + Sandwich verification (both directions)

We test the identity:
    q_BR_hat = -(q_FR - alpha * v)

All amounts are measured in the victim’s *output* token.
Mapping by direction:
  - If victim_dir = x->y (token0 -> token1):
        q_FR     = - front_a1
        q_BR_obs = - back_a1
        v        = - S_net_token1
  - If victim_dir = y->x (token1 -> token0):
        q_FR     = - front_a0
        q_BR_obs = - back_a0
        v        = - S_net_token0

Alpha:
  alpha = attacker_liq_share
  (fallback if NaN/missing): alpha ≈ mint_amount / (L0 + mint_amount)

Outputs:
  - Overall fit stats + per-direction stats
  - Scatter: observed vs predicted BR
  - Scatter: (alpha * v) vs (|FR| - |BR|)
  - CSV with per-cycle results
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except Exception:  # noqa: BLE001
    plt = None

from mev_pipeline.paths import MEV_OUT_DIR, discover_tidy_path


def discover_default_sandwich_path() -> Path:
    """Prefer current `mev_collect.py` output naming, with backward-compatible fallbacks."""
    return discover_tidy_path(MEV_OUT_DIR, "sandwich_attacks_tidy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify q_BR_hat = -(q_FR - alpha*v) on (JIT-)sandwich rows.")
    p.add_argument(
        "--in",
        dest="in_path",
        default=str(discover_default_sandwich_path()),
        help="Input tidy CSV (default: %(default)s).",
    )
    p.add_argument(
        "--pattern-type",
        default="JIT-Sandwich",
        help="Optional filter on `pattern_type` (default: 'JIT-Sandwich'). Set empty to disable filtering.",
    )
    return p.parse_args()


DIR_MAP = {
    "x->y": "x_to_y",
    "x_to_y": "x_to_y",
    "x2y": "x_to_y",
    "0->1": "x_to_y",
    "0to1": "x_to_y",
    "0-1": "x_to_y",
    "01": "x_to_y",
    "y->x": "y_to_x",
    "y_to_x": "y_to_x",
    "y2x": "y_to_x",
    "1->0": "y_to_x",
    "1to0": "y_to_x",
    "1-0": "y_to_x",
    "10": "y_to_x",
}

# --- 6) Metrics ---------------------------------------------------------------
def fit_stats(df_in: pd.DataFrame) -> dict:
    """Return basic fit metrics for q_BR_obs vs q_BR_hat."""
    if df_in.empty:
        return {"n": 0}
    y = df_in["q_BR_obs"].to_numpy()
    yhat = df_in["q_BR_hat"].to_numpy()

    # Correlation
    corr = np.corrcoef(y, yhat)[0, 1] if np.std(yhat) > 0 else np.nan

    # RMSE
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))

    # MAPE (guard against division by ~0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.median(np.abs((y - yhat) / yhat))
    mape = float(mape) if np.isfinite(mape) else np.nan

    # % of cycles with |BR| < |FR|
    share_smaller = float(np.mean(np.abs(df_in["q_BR_obs"]) < np.abs(df_in["q_FR"])))

    # Relationship alpha*v vs (|FR| - |BR|)
    av  = (df_in["alpha"] * df_in["v"]).to_numpy()
    gap = (np.abs(df_in["q_FR"]) - np.abs(df_in["q_BR_obs"])).to_numpy()
    av_gap_corr = np.corrcoef(av, gap)[0, 1] if (np.std(av) > 0 and np.std(gap) > 0) else np.nan

    # OLS: y ≈ a + b yhat  (we want a≈0, b≈1)
    X = np.column_stack([np.ones(len(yhat)), yhat])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    intercept, slope = map(float, beta)

    return {
        "n": int(len(df_in)),
        "corr_obs_hat": float(corr) if np.isfinite(corr) else np.nan,
        "rmse": rmse,
        "median_abs_pct_error": mape,
        "share_|BR|<|FR|": share_smaller,
        "corr(alpha*v, |FR|-|BR|)": float(av_gap_corr) if np.isfinite(av_gap_corr) else np.nan,
        "ols_intercept": intercept,
        "ols_slope": slope,
    }

def main() -> None:
    args = parse_args()
    path = Path(args.in_path)
    df = pd.read_csv(path, low_memory=False)
    if args.pattern_type and "pattern_type" in df.columns:
        want = str(args.pattern_type).strip().lower()
        df = df[df["pattern_type"].astype(str).str.strip().str.lower() == want].copy()

    # Normalize the direction field to a stable pair of labels.
    vdir_raw = df["victim_dir"].astype(str).str.strip().str.lower()
    vdir = vdir_raw.map(DIR_MAP)
    is_xy = vdir == "x_to_y"

    alpha = pd.to_numeric(df["attacker_liq_share"], errors="coerce")
    front_a1 = pd.to_numeric(df.get("front_a1", np.nan), errors="coerce")
    front_a0 = pd.to_numeric(df.get("front_a0", np.nan), errors="coerce")
    back_a1 = pd.to_numeric(df.get("back_a1", np.nan), errors="coerce")
    back_a0 = pd.to_numeric(df.get("back_a0", np.nan), errors="coerce")
    s1 = pd.to_numeric(df.get("S_net_token1", np.nan), errors="coerce")
    s0 = pd.to_numeric(df.get("S_net_token0", np.nan), errors="coerce")

    q_fr = -np.where(is_xy, front_a1, front_a0)
    q_br_obs = -np.where(is_xy, back_a1, back_a0)
    v = -np.where(is_xy, s1, s0)
    q_br_hat = -(q_fr - alpha * v)

    res = pd.DataFrame(
        {
            "victim_dir": vdir,
            "q_FR": q_fr,
            "v": v,
            "alpha": alpha,
            "q_BR_obs": q_br_obs,
            "q_BR_hat": q_br_hat,
        }
    ).replace([np.inf, -np.inf], np.nan).dropna()

    overall = fit_stats(res)
    by_dir = res.groupby("victim_dir", dropna=False).apply(fit_stats)

    print("=== Overall ===")
    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\n=== By victim direction ===")
    for direction, stats in by_dir.items():
        print(f"[{direction}]")
        for key, value in stats.items():
            print(f"  {key}: {value}")

    if plt is None:
        print("[warn] matplotlib is not installed; skipping plots.")
        return
    if res.empty:
        return

    plt.figure(figsize=(7, 6))
    plt.scatter(res["q_BR_hat"], res["q_BR_obs"], alpha=0.6)
    lo = float(np.nanmin([res["q_BR_hat"].min(), res["q_BR_obs"].min()]))
    hi = float(np.nanmax([res["q_BR_hat"].max(), res["q_BR_obs"].max()]))
    if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
        plt.plot([lo, hi], [lo, hi])
    plt.xlabel("Predicted back-run (q_BR_hat)")
    plt.ylabel("Observed back-run (q_BR_obs)")
    plt.title("Observed vs Predicted Back-run — both directions\nq_BR_hat = -(q_FR - alpha * v)")
    plt.show()

    plt.figure(figsize=(7, 6))
    plt.scatter(res["alpha"] * res["v"], np.abs(res["q_FR"]) - np.abs(res["q_BR_obs"]), alpha=0.6)
    plt.xlabel("alpha × v")
    plt.ylabel("|q_FR| - |q_BR_obs|")
    plt.title("alpha × v vs |FR| - |BR|  (higher alpha×v ⇒ smaller BR)")
    plt.show()


if __name__ == "__main__":
    main()
