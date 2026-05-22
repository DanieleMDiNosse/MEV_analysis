#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Section 3 — Interactive scatter by STRATEGY with theory overlay

Creates a single interactive scatter plot of Profit vs |σ| where **color**
encodes only the strategy:
- JIT (realized PnL): blue
- Classical Sandwich (realized PnL): orange
- JIT-Sandwich (realized PnL): green
- Back-run candidates (observed PnL): red

No wallet/origin tracking and no address-level highlighting. The default plot
overlays optimized gas-free single-tick profit ceilings using `alpha_max=1`
and line opacity `0.5`. These curves are diagnostic ceilings, not event-level
profit predictions.
Saves as an interactive HTML (default) and optionally a static image if kaleido
is installed.

Inputs (CSV)
------------
• --in-jit       : jit_cycles_tidy_5.csv (preferred; falls back to legacy names)
                    (expects columns: sigma_gross, profit_total_per_x0)
• --in-sand      : sandwich_attacks_tidy_5.csv (preferred; falls back to legacy names)
                    (expects columns: pattern_type in {'Classical','JIT-Sandwich'},
                                     sigma_gross, profit_per_x0)
• --in-backrun   : reverse_backruns_tidy_5.csv (preferred; falls back to legacy names)
                    (expects: sigma_gross, profit_obs_per_x0) [optional]

Usage
-----
python scripts/section3_empirical_simple.py \
  --in-jit ./mev_out/jit_cycles_tidy_5.csv \
  --in-sand ./mev_out/sandwich_attacks_tidy_5.csv \
  --in-backrun ./mev_out/reverse_backruns_tidy_5.csv \
  --out ./mev_out/section3_profit_vs_sigma_strategy_theory.html \
  --png-out ./mev_out/section3_profit_vs_sigma_strategy_theory.pdf \
  --show
"""

from __future__ import annotations
import os
import argparse
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd

from mev_pipeline.paths import discover_tidy_path
from mev_pipeline.plotting import (
    load_csv,
    prepare_backrun_frame,
    prepare_jit_frame,
    prepare_sandwich_frame,
)
from mev_pipeline.theory import (
    backrun_opt_profit_base,
    eps_max_under_slippage_jit,
    jit_profit_star_normalized,
    mixed_profit_normalized,
    sandwich_profit_star,
)

# Plotly
try:
    import plotly.graph_objects as go
except Exception as e:
    raise SystemExit("Plotly is required. Try: pip install plotly kaleido\n" + str(e))


STRATEGY_COLORS = {
    "JIT": "#1f77b4",                 # tab:blue
    "Classical sandwich": "#ff7f0e",  # tab:orange
    "JIT-Sandwich": "#2ca02c",        # tab:green
    "Back-run candidates": "#d62728", # tab:red
    "Back-run Arbitrage": "#d62728",  # tab:red
}


def infer_fee_fraction(fee_input: float) -> float:
    """
    Convert a fee CLI value into a fractional fee.

    Parameters
    ----------
    fee_input:
        Fee passed by the user. Values greater than or equal to one are treated
        as basis points; smaller values are treated as fractions.

    Returns
    -------
    float
        Pool fee fraction, e.g. `0.0005` for the 5 bps pool.

    Notes
    -----
    The dual interpretation keeps the script compatible with previous calls
    that used either `--fee-bps 5` or `--fee-bps 0.0005`.

    Examples
    --------
    >>> infer_fee_fraction(5)
    0.0005
    >>> infer_fee_fraction(0.0005)
    0.0005
    """
    fee = float(fee_input)
    fraction = fee / 10_000.0 if fee >= 1.0 else fee
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"Invalid fee fraction inferred from {fee_input!r}: {fraction}.")
    return fraction


def filter_self_funded(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only self-funded classical sandwich observations.

    Parameters
    ----------
    df:
        Sandwich tidy dataframe subset containing classical sandwich rows. The
        expected swap-delta columns are `front_a0`, `front_a1`, `back_a0`,
        `back_a1`, and `front_dir`; optional token decimal columns are used when
        available.

    Returns
    -------
    pandas.DataFrame
        Copy of `df` restricted to rows where the back-run amount matches the
        front-run amount in the relevant token up to a small token-unit
        tolerance.

    Notes
    -----
    The paper's classical sandwich formulas assume a self-funded pattern. The
    tolerance mirrors `scripts/section3_empirical.py` so the strategy-only plot
    uses the same empirical sample as the address-aware diagnostic.

    Examples
    --------
    >>> empty = pd.DataFrame(columns=["front_a0", "front_a1", "back_a0", "back_a1", "front_dir"])
    >>> filter_self_funded(empty).empty
    True
    """
    required = {"front_a0", "front_a1", "back_a0", "back_a1", "front_dir"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            "Cannot filter self-funded sandwiches because these columns are missing: "
            + ", ".join(missing)
        )

    dec0 = df.get("token0_decimals")
    if dec0 is None:
        dec0 = df.get("dec0")
    if dec0 is None:
        dec0 = pd.Series(6, index=df.index)
    dec0 = dec0.astype(int)

    dec1 = df.get("token1_decimals")
    if dec1 is None:
        dec1 = df.get("dec1")
    if dec1 is None:
        dec1 = pd.Series(18, index=df.index)
    dec1 = dec1.astype(int)

    fa0 = pd.to_numeric(df["front_a0"], errors="coerce").abs().to_numpy()
    ba0 = pd.to_numeric(df["back_a0"], errors="coerce").abs().to_numpy()
    fa1 = pd.to_numeric(df["front_a1"], errors="coerce").abs().to_numpy()
    ba1 = pd.to_numeric(df["back_a1"], errors="coerce").abs().to_numpy()

    front_dir = df["front_dir"].astype(str).to_numpy()
    is_x2y = front_dir == "swap_x2y"

    # Swap amount columns are gross pool deltas. We compare the relevant
    # borrowed token directly; dividing by r here would make the empirical
    # filter inconsistent with the paper's single-tick accounting.
    diff_token1 = (ba1 / (10.0 ** dec1)) - (fa1 / (10.0 ** dec1))
    diff_token0 = (ba0 / (10.0 ** dec0)) - (fa0 / (10.0 ** dec0))
    diff_tokens = np.where(is_x2y, diff_token1, diff_token0)

    rtol = 2e-6
    atol_token1 = 5.0 * (10.0 ** (-dec1))
    atol_token0 = 5.0 * (10.0 ** (-dec0))
    atol = np.where(is_x2y, atol_token1, atol_token0)

    is_self_funded = np.isclose(diff_tokens, 0.0, rtol=rtol, atol=atol)
    return df.loc[is_self_funded].copy()


def mixed_profit_star_grid(
    sigma: float,
    r: float,
    gamma: float,
    alpha_max: float,
    *,
    alpha_grid_n: int,
    eps_grid_n: int,
) -> tuple[float, float, float]:
    """
    Grid-search the valid self-funded mixed JIT-sandwich profit.

    Parameters
    ----------
    sigma:
        Normalized gross victim size.
    r:
        Effective post-fee factor `1 - f`.
    gamma:
        Victim slippage tolerance.
    alpha_max:
        Upper bound for the JIT liquidity-size parameter.
    alpha_grid_n:
        Number of alpha grid points in `[0, alpha_max]`.
    eps_grid_n:
        Number of epsilon grid points in `[0, eps_max(alpha)]`.

    Returns
    -------
    tuple[float, float, float]
        `(profit, epsilon_star, alpha_star)` for the best valid mixed point.
        Returns `(nan, 0, 0)` if no valid self-funded mixed point exists.

    Notes
    -----
    Invalid residual back-runs have `theta_self <= 0` and are returned as NaN by
    `mixed_profit_normalized`, so the grid search cannot convert infeasible
    points into low but valid profits.

    Examples
    --------
    >>> profit, eps, alpha = mixed_profit_star_grid(0.01, 0.9995, 0.01, 1.0, alpha_grid_n=5, eps_grid_n=8)
    >>> np.isfinite(profit) or np.isnan(profit)
    True
    """
    best_profit = -np.inf
    best_eps = 0.0
    best_alpha = 0.0

    for alpha in np.linspace(0.0, alpha_max, int(max(2, alpha_grid_n))):
        eps_max = eps_max_under_slippage_jit(sigma, gamma, r, float(alpha))
        if not np.isfinite(eps_max) or eps_max <= 0.0:
            continue

        eps_grid = np.linspace(0.0, eps_max, int(max(2, eps_grid_n)))
        profits = np.array(
            [mixed_profit_normalized(float(eps), float(alpha), sigma, r) for eps in eps_grid],
            dtype=float,
        )
        if np.all(~np.isfinite(profits)):
            continue

        idx = int(np.nanargmax(profits))
        candidate = float(profits[idx])
        if candidate > best_profit:
            best_profit = candidate
            best_eps = float(eps_grid[idx])
            best_alpha = float(alpha)

    if not np.isfinite(best_profit):
        return (float("nan"), 0.0, 0.0)
    return (best_profit, best_eps, best_alpha)


def bundle_profit_star(
    sigma: float,
    r: float,
    gamma: float,
    alpha_max: float,
    *,
    alpha_grid_n: int,
    eps_grid_n: int,
) -> float:
    """
    Compute the rational mixed-bundle ceiling with pure-JIT fallback.

    Parameters
    ----------
    sigma:
        Normalized gross victim size.
    r:
        Effective post-fee factor `1 - f`.
    gamma:
        Victim slippage tolerance.
    alpha_max:
        Upper bound for the JIT liquidity-size parameter.
    alpha_grid_n:
        Number of alpha grid points for the mixed grid search.
    eps_grid_n:
        Number of epsilon grid points for the mixed grid search.

    Returns
    -------
    float
        `max(JIT*, mixed*)`, using pure JIT whenever the self-funded mixed
        residual is infeasible or unprofitable.

    Notes
    -----
    This is the theoretical comparator for empirical JIT-Sandwich rows: a
    rational searcher can always skip the front-run and run the pure JIT leg.

    Examples
    --------
    >>> bundle_profit_star(0.01, 0.9995, 0.01, 1.0, alpha_grid_n=5, eps_grid_n=8) >= 0.0
    True
    """
    jit_value = jit_profit_star_normalized(sigma, r, alpha_max)
    mixed_value, _, _ = mixed_profit_star_grid(
        sigma,
        r,
        gamma,
        alpha_max,
        alpha_grid_n=alpha_grid_n,
        eps_grid_n=eps_grid_n,
    )
    if np.isfinite(mixed_value) and mixed_value > jit_value:
        return float(mixed_value)
    return float(jit_value)


def build_theory_curves(
    sigma_values: Iterable[float],
    r: float,
    gamma: float,
    alpha_max: float,
    *,
    sandwich_grid_n: int,
    alpha_grid_n: int,
    eps_grid_n: int,
) -> pd.DataFrame:
    """
    Evaluate theoretical profit ceilings on a sigma grid.

    Parameters
    ----------
    sigma_values:
        Non-negative normalized victim sizes where curves are evaluated.
    r:
        Effective post-fee factor `1 - f`.
    gamma:
        Victim slippage tolerance used for sandwich constraints.
    alpha_max:
        Upper bound for the JIT liquidity-size parameter.
    sandwich_grid_n:
        Number of epsilon grid points for the classical sandwich optimum.
    alpha_grid_n:
        Number of alpha grid points for the mixed bundle optimum.
    eps_grid_n:
        Number of epsilon grid points for the mixed bundle optimum.

    Returns
    -------
    pandas.DataFrame
        Columns `sigma`, `profit`, `strategy`, and `curve` suitable for plotting.

    Notes
    -----
    Curves are normalized by the same reserve convention as the empirical
    points and exclude gas/bribe costs.

    Examples
    --------
    >>> out = build_theory_curves([0.0, 0.01], 0.9995, 0.01, 1.0, sandwich_grid_n=8, alpha_grid_n=5, eps_grid_n=8)
    >>> sorted(out["strategy"].unique())
    ['Back-run Arbitrage', 'Classical sandwich', 'JIT', 'JIT-Sandwich']
    """
    rows: list[dict[str, float | str]] = []
    for sigma_in in sigma_values:
        sigma = float(sigma_in)
        rows.extend(
            [
                {
                    "sigma": sigma,
                    "profit": jit_profit_star_normalized(sigma, r, alpha_max),
                    "strategy": "JIT",
                    "curve": "Theory: JIT*",
                },
                {
                    "sigma": sigma,
                    "profit": sandwich_profit_star(sigma, r, gamma, grid_n=sandwich_grid_n)[1],
                    "strategy": "Classical sandwich",
                    "curve": "Theory: sandwich*",
                },
                {
                    "sigma": sigma,
                    "profit": bundle_profit_star(
                        sigma,
                        r,
                        gamma,
                        alpha_max,
                        alpha_grid_n=alpha_grid_n,
                        eps_grid_n=eps_grid_n,
                    ),
                    "strategy": "JIT-Sandwich",
                    "curve": "Theory: max(JIT*, mixed*)",
                },
                {
                    "sigma": sigma,
                    "profit": backrun_opt_profit_base(1.0, r, sigma),
                    "strategy": "Back-run Arbitrage",
                    "curve": "Theory: back-run*",
                },
            ]
        )

    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna()


# ---------------- Main ----------------

def main() -> None:
    """
    Run the strategy-only empirical profit plot workflow.

    Parameters
    ----------
    None
        Command-line arguments are parsed from `sys.argv`.

    Returns
    -------
    None
        Writes an interactive HTML figure and, when requested, a static image.

    Notes
    -----
    The figure intentionally excludes wallet/origin identifiers. The empirical
    layer is colored only by strategy, while the semi-transparent theory layer
    is evaluated from the Section 3 optimized gas-free ceilings. Those curves
    use common plotting parameters and should not be read as fitted
    event-level predictions.

    Examples
    --------
    Run from the repository root:

    `python scripts/section3_empirical_simple.py --png-out mev_out/section3_profit_vs_sigma_strategy_theory.pdf`
    """
    repo_root = Path(__file__).resolve().parents[1]
    mev_out = repo_root / "mev_out"
    default_jit = discover_tidy_path(mev_out, 'jit_cycles_tidy')
    default_sand = discover_tidy_path(mev_out, 'sandwich_attacks_tidy')
    default_br = discover_tidy_path(mev_out, 'reverse_backruns_tidy')

    ap = argparse.ArgumentParser(
        description="Interactive scatter: Profit vs |σ|, color = strategy, with optional theory overlay (Plotly)"
    )
    ap.add_argument('--in-jit', default=str(default_jit), help='Path to JIT tidy CSV (default: %(default)s).')
    ap.add_argument('--in-sand', default=str(default_sand), help='Path to sandwich tidy CSV (default: %(default)s).')
    ap.add_argument('--in-backrun', default=str(default_br), help='Path to reverse back-run tidy CSV (default: %(default)s).')
    ap.add_argument('--out', default=str(mev_out / 'section3_profit_vs_sigma_strategy_theory.html'),
                    help='Output HTML path for the interactive figure.')
    ap.add_argument('--png-out', default='',
                    help='Optional static image path, e.g. PNG/PDF/SVG (requires kaleido).')
    ap.add_argument('--signed-sigma', action='store_true', help='Use signed σ instead of absolute value')
    ap.add_argument('--width', type=int, default=1100, help='Figure width in px (default: 1100)')
    ap.add_argument('--height', type=int, default=700, help='Figure height in px (default: 700)')
    ap.add_argument('--show', action='store_true', help='Open the figure after saving')
    ap.add_argument(
        '--keep-non-self-funded-classical',
        action='store_true',
        help='Do not filter classical sandwich rows to the self-funded sample.',
    )
    ap.add_argument(
        '--theory-overlay',
        dest='theory_overlay',
        action='store_true',
        default=True,
        help='Overlay theoretical gas-free profit ceilings (default).',
    )
    ap.add_argument(
        '--no-theory-overlay',
        dest='theory_overlay',
        action='store_false',
        help='Disable theoretical profit curves.',
    )
    ap.add_argument(
        '--theory-alpha',
        type=float,
        default=0.5,
        help='Opacity for theoretical curves (default: 0.5).',
    )
    ap.add_argument(
        '--gamma',
        type=float,
        default=0.01,
        help='Victim slippage tolerance used by sandwich theory curves (default: 0.01).',
    )
    ap.add_argument(
        '--alpha-max',
        type=float,
        default=1.0,
        help='Maximum JIT liquidity-size parameter used by JIT and mixed theory curves (default: 1.0).',
    )
    ap.add_argument(
        '--theory-points',
        type=int,
        default=160,
        help='Number of sigma grid points for theory curves (default: 160).',
    )
    ap.add_argument(
        '--sandwich-grid-n',
        type=int,
        default=128,
        help='Epsilon grid size for the classical sandwich theoretical optimum (default: 128).',
    )
    ap.add_argument(
        '--mixed-alpha-grid-n',
        type=int,
        default=61,
        help='Alpha grid size for the mixed theoretical optimum (default: 61).',
    )
    ap.add_argument(
        '--mixed-eps-grid-n',
        type=int,
        default=96,
        help='Epsilon grid size for the mixed theoretical optimum (default: 96).',
    )
    ap.add_argument(
        '--max-theory-sigma',
        type=float,
        default=None,
        help='Optional upper bound for theory curves. Defaults to the maximum empirical |sigma|.',
    )
    ap.add_argument(
        '--fee-bps', '--fee_bps',
        dest='fee_bps',
        type=float,
        default=5.0,
        help="Pool fee tier used for σ-threshold guide lines. Accepts basis points (e.g., 5, 30, 100) or a fraction (e.g., 0.0005).",
    )
    args = ap.parse_args()

    # Load CSVs
    jit_df = load_csv(args.in_jit, strict=False)
    sand_df = load_csv(args.in_sand, strict=False)
    br_df = load_csv(args.in_backrun, strict=False)

    # Build per-strategy frames. Classical sandwiches are filtered to the
    # self-funded subset by default because that is the empirical counterpart of
    # the Section 3 classical-sandwich formula.
    use_abs = not args.signed_sigma
    frames = []

    df_jit = prepare_jit_frame(jit_df, use_abs_sigma=use_abs, include_origin=False).rename(columns={"label": "strategy"})
    if not df_jit.empty:
        frames.append(df_jit)

    classical_sand = pd.DataFrame()
    jit_sand = pd.DataFrame()
    if not sand_df.empty:
        if "pattern_type" not in sand_df.columns:
            raise SystemExit("Sandwich tidy output is missing required column `pattern_type`.")
        pattern = sand_df["pattern_type"].astype(str).str.strip().str.lower()
        classical_sand = sand_df.loc[pattern == "classical"].copy()
        jit_sand = sand_df.loc[pattern == "jit-sandwich"].copy()
        if not args.keep_non_self_funded_classical and not classical_sand.empty:
            classical_before = len(classical_sand)
            classical_sand = filter_self_funded(classical_sand)
            print(
                f"Classical sandwich self-funded filter: kept {len(classical_sand):,} "
                f"of {classical_before:,} rows."
            )

    df_sand_class = prepare_sandwich_frame(
        classical_sand,
        kind="classical",
        label="Classical sandwich",
        use_abs_sigma=use_abs,
        include_origin=False,
        include_threshold=False,
    ).rename(columns={"label": "strategy"})
    if not df_sand_class.empty:
        frames.append(df_sand_class)

    df_sand_jit = prepare_sandwich_frame(
        jit_sand,
        kind="jit-sandwich",
        label="JIT-Sandwich",
        use_abs_sigma=use_abs,
        include_origin=False,
        include_threshold=False,
    ).rename(columns={"label": "strategy"})
    if not df_sand_jit.empty:
        frames.append(df_sand_jit)

    df_back = prepare_backrun_frame(
        br_df,
        use_abs_sigma=use_abs,
        include_origin=False,
        include_threshold=False,
    ).rename(columns={"label": "strategy"})
    if not df_back.empty:
        frames.append(df_back)

    if not frames:
        raise SystemExit("No data to plot. Check your CSV paths and required columns.")

    df_all = pd.concat(frames, ignore_index=True)

    # Validate theory knobs before plotting.
    if args.theory_alpha < 0.0 or args.theory_alpha > 1.0:
        raise SystemExit("--theory-alpha must be in [0, 1].")
    if args.gamma < 0.0:
        raise SystemExit("--gamma must be non-negative.")
    if args.alpha_max < 0.0:
        raise SystemExit("--alpha-max must be non-negative.")

    fig = go.Figure()
    fee_fraction = infer_fee_fraction(args.fee_bps)
    r = 1.0 - fee_fraction

    if args.theory_overlay and args.signed_sigma:
        print("[warn] Skipping theory overlay because --signed-sigma was requested.")
    elif args.theory_overlay:
        max_sigma = args.max_theory_sigma
        if max_sigma is None:
            max_sigma = float(pd.to_numeric(df_all["sigma"], errors="coerce").max())
        if not np.isfinite(max_sigma) or max_sigma <= 0.0:
            max_sigma = max(fee_fraction * 10.0, 1e-3)

        sigma_grid = np.linspace(0.0, float(max_sigma), int(max(2, args.theory_points)))
        theory_df = build_theory_curves(
            sigma_grid,
            r,
            float(args.gamma),
            float(args.alpha_max),
            sandwich_grid_n=int(args.sandwich_grid_n),
            alpha_grid_n=int(args.mixed_alpha_grid_n),
            eps_grid_n=int(args.mixed_eps_grid_n),
        )
        for curve_name, g_curve in theory_df.groupby("curve", sort=False):
            strategy = str(g_curve["strategy"].iloc[0])
            fig.add_trace(
                go.Scatter(
                    x=g_curve["sigma"],
                    y=g_curve["profit"],
                    mode="lines",
                    name=curve_name,
                    legendgroup=f"theory::{strategy}",
                    line=dict(color=STRATEGY_COLORS.get(strategy, "#444444"), width=2.4),
                    opacity=float(args.theory_alpha),
                    hovertemplate=(
                        f"{curve_name}<br>"
                        "|σ|: %{{x:.6g}}<br>"
                        "Ceiling profit: %{{y:.6g}}<extra></extra>"
                    ),
                )
            )

    hovertemplate = (
        "Strategy: %{customdata[0]}<br>"
        "|σ|: %{x:.6g}<br>"
        "Realized profit: %{y:.6g}<extra></extra>"
    )
    for strategy in STRATEGY_COLORS:
        g_strategy = df_all[df_all["strategy"] == strategy]
        if g_strategy.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=g_strategy["sigma"],
                y=g_strategy["profit"],
                mode="markers",
                name=f"Empirical: {strategy}",
                legendgroup=f"empirical::{strategy}",
                marker=dict(
                    symbol="circle",
                    color=STRATEGY_COLORS[strategy],
                    size=6,
                    opacity=0.65,
                    line=dict(width=0),
                ),
                customdata=np.stack([g_strategy["strategy"]], axis=1),
                hovertemplate=hovertemplate,
            )
        )

    x_title = "|σ|" if use_abs else "σ"
    fig.update_layout(
        title=None,
        width=args.width,
        height=args.height,
        legend_title_text='Layer / strategy',
        font=dict(size=15),
        legend=dict(
            x=1.01,
            y=1.0,
            xanchor='left',
            yanchor='top',
            font=dict(size=13),
            title=dict(font=dict(size=14)),
        ),
        xaxis_title=x_title,
        yaxis_title='Normalized profit',
        template='plotly_white',
        margin=dict(l=70, r=20, t=20, b=70),
    )

    if args.fee_bps is not None and use_abs:
        # Paper §3: back-run profitability threshold (Eq. 13):
        #   σ_min^br = (1/sqrt(r) - 1)/r ≈ f/2 for small f.
        sigma_min_br = (1.0 / np.sqrt(r) - 1.0) / r

        # Sandwich profit turns on at σ > σ_min(ε); as ε→0+, σ_min → (1-r)/r^2 ≈ f.
        sigma_min_sand_eps0 = (1.0 - r) / (r * r)

        c_br = '#6b7280'
        c_sand = '#111827'
        fig.add_vline(x=sigma_min_br, line_dash='dash', line_color=c_br, opacity=0.65)
        fig.add_vline(x=sigma_min_sand_eps0, line_dash='dot', line_color=c_sand, opacity=0.65)

        # Dummy traces to label the vertical guide lines in the legend.
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color=c_br, dash='dash'),
                                 name='σ_min back-run', hoverinfo='skip', showlegend=True))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color=c_sand, dash='dot'),
                                 name='σ_min sandwich (ε→0)', hoverinfo='skip', showlegend=True))

    # Save HTML
    out_html = args.out
    os.makedirs(os.path.dirname(out_html) or '.', exist_ok=True)
    fig.write_html(out_html, include_plotlyjs='cdn', full_html=True)
    print(f"Saved interactive HTML → {out_html}")

    # Optional static image. The legacy flag name is kept for compatibility, but
    # Plotly/Kaleido chooses the format from the extension.
    if args.png_out:
        try:
            import plotly.io as pio
            os.makedirs(os.path.dirname(args.png_out) or '.', exist_ok=True)
            pio.write_image(fig, args.png_out, width=args.width, height=args.height, scale=2)
            print(f"Saved static image → {args.png_out}")
        except Exception as e:
            print(f"[warn] Could not export static image. Install 'kaleido'. Error: {e}")

    if args.show:
        fig.show()

if __name__ == '__main__':
    main()
