#!/usr/bin/env python3
"""
Build reproducible figures for the Section 3 empirical extension outputs.

The script reads the validated event-level CSVs in ``mev_out/`` and writes
interactive HTML plus static PNG/PDF figures.  It does not recompute the
underlying empirical analyses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from mev_pipeline.paths import MEV_OUT_DIR, REPO_ROOT


STRATEGY_RENAMES = {"ReverseBackrun": "Reverse back-run candidates"}
STRATEGY_ORDER = ["Pure JIT", "JIT-Sandwich", "Classical", "Reverse back-run candidates"]
STRATEGY_COLORS = {
    "Pure JIT": "#1f77b4",
    "JIT-Sandwich": "#d62728",
    "Classical": "#2ca02c",
    "Reverse back-run candidates": "#9467bd",
}
TICK_CLASS_ORDER = ["single_tick", "local_multi_tick", "relevant_multi_tick"]
TICK_CLASS_LABELS = {
    "single_tick": "Single tick",
    "local_multi_tick": "Local multi-tick",
    "relevant_multi_tick": "Relevant multi-tick",
}


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Parameters
    ----------
    None

    Returns
    -------
    argparse.Namespace
        Input paths, output directory, paper figure directory, and export
        options.

    Notes
    -----
    Defaults use the CSVs produced by the Section 3 extension scripts.  Static
    image export requires the already-installed Plotly/Kaleido stack.

    Examples
    --------
    >>> parse_args()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        description="Create figures from validated Section 3 empirical extension CSVs."
    )
    parser.add_argument(
        "--alpha",
        type=Path,
        default=MEV_OUT_DIR / "section3_alpha_distribution.csv",
        help="Observed alpha distribution CSV.",
    )
    parser.add_argument(
        "--event-level",
        type=Path,
        default=MEV_OUT_DIR / "section3_event_level_theory_vs_realized.csv",
        help="Event-level theory-vs-realized CSV.",
    )
    parser.add_argument(
        "--gas",
        type=Path,
        default=MEV_OUT_DIR / "section3_net_profit_after_gas.csv",
        help="Gas-only net profit CSV.",
    )
    parser.add_argument(
        "--tick",
        type=Path,
        default=MEV_OUT_DIR / "section3_tick_crossing_diagnostics.csv",
        help="Tick-crossing diagnostics CSV.",
    )
    parser.add_argument(
        "--slippage-summary",
        type=Path,
        default=MEV_OUT_DIR / "section3_slippage_coverage_summary.csv",
        help="Slippage coverage summary CSV.",
    )
    parser.add_argument(
        "--slippage-event",
        type=Path,
        default=MEV_OUT_DIR / "section3_slippage_event_level.csv",
        help="Slippage event-level CSV.",
    )
    parser.add_argument(
        "--complete-comparison",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_profit_comparison.csv",
        help="Complete-parameter profit comparison CSV.",
    )
    parser.add_argument(
        "--complete-net",
        type=Path,
        default=MEV_OUT_DIR / "section3_complete_parameter_net_profit.csv",
        help="Complete-parameter gas-adjusted profit comparison CSV.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=MEV_OUT_DIR / "section3_extension_figures",
        help="Output directory for HTML, PNG, PDF, tables, and metadata.",
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "figures_st_app",
        help="Optional paper figure directory for PDF copies. Use 'none' to disable.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1050,
        help="Static export width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=700,
        help="Static export height in pixels.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Static export scale factor.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], *, label: str) -> None:
    """
    Validate that a dataframe contains required columns.

    Parameters
    ----------
    df:
        Dataframe to check.
    columns:
        Required column names.
    label:
        Human-readable input label for error messages.

    Returns
    -------
    None
        Raises ``ValueError`` when one or more columns are missing.

    Notes
    -----
    These checks catch schema drift before figures are generated.  They do not
    validate the scientific assumptions of the upstream analysis.

    Examples
    --------
    >>> require_columns(pd.DataFrame({"x": [1]}), ["x"], label="demo")
    """
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def read_csv_checked(path: Path, columns: Iterable[str]) -> pd.DataFrame:
    """
    Read a CSV and validate its required columns.

    Parameters
    ----------
    path:
        CSV path to read.
    columns:
        Column names required by downstream figures.

    Returns
    -------
    pandas.DataFrame
        Loaded dataframe with the expected schema.

    Notes
    -----
    The function fails early if an input file is missing, because silently
    skipping a figure would make the visual report incomplete.

    Examples
    --------
    >>> read_csv_checked(Path("x.csv"), ["strategy"])  # doctest: +SKIP
    """
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    df = pd.read_csv(path, low_memory=False)
    require_columns(df, columns, label=str(path))
    if "strategy" in df.columns:
        df["strategy"] = df["strategy"].replace(STRATEGY_RENAMES)
    return df


def as_numeric(series: pd.Series) -> pd.Series:
    """
    Convert a series to floating point values.

    Parameters
    ----------
    series:
        Input series with numeric or string values.

    Returns
    -------
    pandas.Series
        Floating point series with invalid values set to NaN.

    Notes
    -----
    Plotting code uses this helper to avoid pandas object dtypes silently
    changing axis behavior.

    Examples
    --------
    >>> as_numeric(pd.Series(["1", "bad"])).isna().tolist()
    [False, True]
    """
    return pd.to_numeric(series, errors="coerce")


def finite_rows(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """
    Keep rows with finite numeric values in selected columns.

    Parameters
    ----------
    df:
        Input dataframe.
    columns:
        Columns that must be finite after numeric conversion.

    Returns
    -------
    pandas.DataFrame
        Filtered copy with selected columns converted to numeric dtype.

    Notes
    -----
    The original dataframe is not modified.  This keeps filtering decisions
    local to the figure being constructed.

    Examples
    --------
    >>> finite_rows(pd.DataFrame({"x": [1, np.nan]}), ["x"]).shape[0]
    1
    """
    work = df.copy()
    mask = pd.Series(True, index=work.index)
    for column in columns:
        work[column] = as_numeric(work[column])
        mask &= np.isfinite(work[column])
    return work.loc[mask].copy()


def ordered_strategies(df: pd.DataFrame) -> list[str]:
    """
    Return strategy labels in a stable presentation order.

    Parameters
    ----------
    df:
        Dataframe containing a ``strategy`` column.

    Returns
    -------
    list[str]
        Strategy labels ordered by known Section 3 strategy order, followed by
        any unexpected labels sorted alphabetically.

    Notes
    -----
    Stable ordering makes figures comparable across reruns.

    Examples
    --------
    >>> ordered_strategies(pd.DataFrame({"strategy": ["Classical", "Pure JIT"]}))
    ['Pure JIT', 'Classical']
    """
    observed = set(df["strategy"].dropna().astype(str))
    ordered = [name for name in STRATEGY_ORDER if name in observed]
    ordered.extend(sorted(observed.difference(ordered)))
    return ordered


def apply_common_layout(fig: go.Figure, *, title: str) -> go.Figure:
    """
    Apply a consistent visual layout.

    Parameters
    ----------
    fig:
        Plotly figure to style.
    title:
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        The same figure object with layout updates applied.

    Notes
    -----
    The style is intentionally restrained for paper diagnostics: white
    background, readable grid lines, and no decorative effects.

    Examples
    --------
    >>> isinstance(apply_common_layout(go.Figure(), title="Demo"), go.Figure)
    True
    """
    fig.update_layout(
        title=title,
        template="plotly_white",
        font=dict(size=13),
        legend_title_text="Strategy",
        margin=dict(l=70, r=35, t=80, b=70),
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor="#333333", mirror=True)
    fig.update_yaxes(showline=True, linewidth=1, linecolor="#333333", mirror=True)
    return fig


def plot_alpha_distribution(alpha: pd.DataFrame) -> go.Figure:
    """
    Plot the observed liquidity multiple distribution.

    Parameters
    ----------
    alpha:
        Event-level alpha dataframe with ``strategy``, ``alpha``, and
        ``log10_alpha`` columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Histogram of ``log10(alpha)`` by strategy.

    Notes
    -----
    The vertical line at zero corresponds to ``alpha = 1``, the conservative
    baseline used by the theoretical curves.

    Examples
    --------
    >>> plot_alpha_distribution(pd.DataFrame({"strategy": ["Pure JIT"], "alpha": [2.0], "log10_alpha": [0.30103]}))  # doctest: +SKIP
    """
    work = finite_rows(alpha, ["alpha", "log10_alpha"])
    fig = go.Figure()
    for strategy in ordered_strategies(work):
        data = work.loc[work["strategy"].eq(strategy)]
        fig.add_trace(
            go.Histogram(
                x=data["log10_alpha"],
                histnorm="probability density",
                nbinsx=38,
                name=strategy,
                marker_color=STRATEGY_COLORS.get(strategy, "#555555"),
                opacity=0.68,
                hovertemplate=(
                    "strategy=%{fullData.name}<br>"
                    "log10(alpha)=%{x:.3f}<br>"
                    "density=%{y:.3f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(barmode="overlay")
    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color="#222222",
        annotation_text="alpha = 1",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="log10(alpha), where alpha = share / (1 - share)")
    fig.update_yaxes(title_text="Density")
    return apply_common_layout(fig, title="Observed liquidity multiple distribution")


def plot_theory_vs_realized(event_level: pd.DataFrame) -> go.Figure:
    """
    Plot event-level realized profit against theoretical prediction.

    Parameters
    ----------
    event_level:
        Event-level theory-vs-realized dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Scatter plot with a ``y = x`` reference line.

    Notes
    -----
    Only comparable rows with finite normalized gross profits are plotted.  Gas
    costs are intentionally excluded to keep this figure on the gross AMM
    profit question.

    Examples
    --------
    >>> plot_theory_vs_realized(pd.DataFrame({"strategy": ["Classical"], "comparable": [True], "theory_profit_per_x0": [1e-6], "realized_profit_per_x0": [1e-6]}))  # doctest: +SKIP
    """
    work = event_level.loc[event_level["comparable"].astype(bool)].copy()
    work = finite_rows(work, ["theory_profit_per_x0", "realized_profit_per_x0"])

    fig = go.Figure()
    for strategy in ordered_strategies(work):
        data = work.loc[work["strategy"].eq(strategy)]
        fig.add_trace(
            go.Scattergl(
                x=data["theory_profit_per_x0"],
                y=data["realized_profit_per_x0"],
                mode="markers",
                name=strategy,
                marker=dict(
                    color=STRATEGY_COLORS.get(strategy, "#555555"),
                    size=6,
                    opacity=0.58,
                ),
                customdata=np.stack([data["bundle_key"].astype(str)], axis=-1)
                if "bundle_key" in data.columns
                else None,
                hovertemplate=(
                    "strategy=%{fullData.name}<br>"
                    "theory=%{x:.3e}<br>"
                    "realized=%{y:.3e}<br>"
                    "bundle=%{customdata[0]}<extra></extra>"
                )
                if "bundle_key" in data.columns
                else (
                    "strategy=%{fullData.name}<br>"
                    "theory=%{x:.3e}<br>"
                    "realized=%{y:.3e}<extra></extra>"
                ),
            )
        )

    values = pd.concat([work["theory_profit_per_x0"], work["realized_profit_per_x0"]])
    lo = float(values.min())
    hi = float(values.max())
    pad = 0.05 * max(abs(lo), abs(hi), 1e-12)
    fig.add_trace(
        go.Scatter(
            x=[lo - pad, hi + pad],
            y=[lo - pad, hi + pad],
            mode="lines",
            line=dict(color="#222222", dash="dash"),
            name="y = x",
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title_text="Theoretical gross profit per x0")
    fig.update_yaxes(title_text="Realized gross profit per x0")
    return apply_common_layout(fig, title="Event-level theory versus realized gross profit")


def plot_residuals_by_sigma(event_level: pd.DataFrame) -> go.Figure:
    """
    Plot event-level residuals against victim trade size.

    Parameters
    ----------
    event_level:
        Event-level theory-vs-realized dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Scatter plot of ``realized - theory`` residuals versus ``sigma_gross``.

    Notes
    -----
    The x-axis uses a log scale because ``sigma_gross`` spans several orders of
    magnitude and is strictly positive in the validated output.

    Examples
    --------
    >>> plot_residuals_by_sigma(pd.DataFrame({"strategy": ["Classical"], "comparable": [True], "sigma_gross": [1e-3], "residual_per_x0": [0.0]}))  # doctest: +SKIP
    """
    work = event_level.loc[event_level["comparable"].astype(bool)].copy()
    work = finite_rows(work, ["sigma_gross", "residual_per_x0"])
    work = work.loc[work["sigma_gross"].gt(0.0)].copy()

    fig = go.Figure()
    for strategy in ordered_strategies(work):
        data = work.loc[work["strategy"].eq(strategy)]
        fig.add_trace(
            go.Scattergl(
                x=data["sigma_gross"],
                y=data["residual_per_x0"],
                mode="markers",
                name=strategy,
                marker=dict(
                    color=STRATEGY_COLORS.get(strategy, "#555555"),
                    size=6,
                    opacity=0.55,
                ),
                hovertemplate=(
                    "strategy=%{fullData.name}<br>"
                    "sigma=%{x:.3e}<br>"
                    "residual=%{y:.3e}<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#222222")
    fig.update_xaxes(title_text="sigma_gross", type="log")
    fig.update_yaxes(title_text="Residual per x0: realized - theory")
    return apply_common_layout(fig, title="Event-level residuals by trade size")


def plot_gas_net_profit(gas: pd.DataFrame) -> go.Figure:
    """
    Plot gross versus gas-only net profit.

    Parameters
    ----------
    gas:
        Gas-only net profit dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Two-panel figure with event-level gross/net scatter and by-strategy
        median gross, gas cost, and net bars.

    Notes
    -----
    Only rows with complete gas data enter the figure.  Bribes are not included
    in either panel.

    Examples
    --------
    >>> plot_gas_net_profit(pd.DataFrame({"strategy": ["Classical"], "complete_gas": [True], "gross_profit_per_x0": [2e-6], "net_profit_per_x0": [1e-6], "gas_cost_per_x0": [1e-6]}))  # doctest: +SKIP
    """
    work = gas.loc[gas["complete_gas"].astype(bool)].copy()
    work = finite_rows(work, ["gross_profit_per_x0", "net_profit_per_x0", "gas_cost_per_x0"])
    strategies = ordered_strategies(work)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Event-level gross versus net", "Median components by strategy"),
        horizontal_spacing=0.13,
    )
    for strategy in strategies:
        data = work.loc[work["strategy"].eq(strategy)]
        fig.add_trace(
            go.Scattergl(
                x=data["gross_profit_per_x0"],
                y=data["net_profit_per_x0"],
                mode="markers",
                name=strategy,
                marker=dict(
                    color=STRATEGY_COLORS.get(strategy, "#555555"),
                    size=6,
                    opacity=0.55,
                ),
                hovertemplate=(
                    "strategy=%{fullData.name}<br>"
                    "gross=%{x:.3e}<br>"
                    "net=%{y:.3e}<extra></extra>"
                ),
                showlegend=True,
            ),
            row=1,
            col=1,
        )

    values = pd.concat([work["gross_profit_per_x0"], work["net_profit_per_x0"]])
    lo = float(values.min())
    hi = float(values.max())
    pad = 0.05 * max(abs(lo), abs(hi), 1e-12)
    fig.add_trace(
        go.Scatter(
            x=[lo - pad, hi + pad],
            y=[lo - pad, hi + pad],
            mode="lines",
            line=dict(color="#222222", dash="dash"),
            name="no gas cost",
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#555555", row=1, col=1)

    summary = (
        work.groupby("strategy")
        .agg(
            gross_median=("gross_profit_per_x0", "median"),
            gas_cost_median=("gas_cost_per_x0", "median"),
            net_median=("net_profit_per_x0", "median"),
        )
        .reindex(strategies)
    )
    components = [
        ("Gross", "gross_median", "#1f77b4"),
        ("Gas cost", "gas_cost_median", "#ff7f0e"),
        ("Net", "net_median", "#2ca02c"),
    ]
    for label, column, color in components:
        fig.add_trace(
            go.Bar(
                x=summary.index,
                y=summary[column],
                name=label,
                marker_color=color,
                hovertemplate=f"{label}<br>strategy=%{{x}}<br>median=%{{y:.3e}}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Gross profit per x0", row=1, col=1)
    fig.update_yaxes(title_text="Net profit per x0", row=1, col=1)
    fig.update_xaxes(title_text="Strategy", row=1, col=2)
    fig.update_yaxes(title_text="Median per x0", row=1, col=2)
    return apply_common_layout(fig, title="Gas-only net profit diagnostics")


def plot_tick_crossing(tick: pd.DataFrame) -> go.Figure:
    """
    Plot tick-crossing classes and residual magnitudes.

    Parameters
    ----------
    tick:
        Tick-crossing diagnostics dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Two-panel figure with strategy-level tick-class shares and residual
        magnitudes by tick-crossing class.

    Notes
    -----
    Residuals come from Point 1 and remain gross AMM residuals.  This figure
    only diagnoses whether tick crossing aligns with those residuals.

    Examples
    --------
    >>> plot_tick_crossing(pd.DataFrame({"strategy": ["Classical"], "tick_crossing_class": ["single_tick"], "point1_abs_residual_per_x0": [1e-8]}))  # doctest: +SKIP
    """
    require_columns(tick, ["strategy", "tick_crossing_class", "point1_abs_residual_per_x0"], label="tick")
    strategies = ordered_strategies(tick)
    share_table = (
        tick.assign(n=1)
        .pivot_table(
            index="strategy",
            columns="tick_crossing_class",
            values="n",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(index=strategies, columns=TICK_CLASS_ORDER, fill_value=0)
    )
    share_table = share_table.div(share_table.sum(axis=1), axis=0).fillna(0.0)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Tick-crossing class share", "Point 1 absolute residual by class"),
        horizontal_spacing=0.13,
    )
    class_colors = {
        "single_tick": "#2ca02c",
        "local_multi_tick": "#ff7f0e",
        "relevant_multi_tick": "#d62728",
    }
    for tick_class in TICK_CLASS_ORDER:
        fig.add_trace(
            go.Bar(
                x=share_table.index,
                y=share_table[tick_class],
                name=TICK_CLASS_LABELS[tick_class],
                marker_color=class_colors[tick_class],
                hovertemplate="%{fullData.name}<br>strategy=%{x}<br>share=%{y:.1%}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    residuals = finite_rows(tick, ["point1_abs_residual_per_x0"])
    residuals = residuals.loc[residuals["point1_abs_residual_per_x0"].gt(0.0)].copy()
    for tick_class in TICK_CLASS_ORDER:
        data = residuals.loc[residuals["tick_crossing_class"].eq(tick_class)]
        fig.add_trace(
            go.Box(
                x=[TICK_CLASS_LABELS[tick_class]] * len(data),
                y=data["point1_abs_residual_per_x0"],
                name=TICK_CLASS_LABELS[tick_class],
                marker_color=class_colors[tick_class],
                boxpoints=False,
                showlegend=False,
                hovertemplate="%{x}<br>abs residual=%{y:.3e}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Strategy", row=1, col=1)
    fig.update_yaxes(title_text="Share of events", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title_text="Tick-crossing class", row=1, col=2)
    fig.update_yaxes(title_text="Absolute residual per x0", type="log", row=1, col=2)
    return apply_common_layout(fig, title="Tick-crossing diagnostics")


def plot_slippage_coverage(summary: pd.DataFrame, event_level: pd.DataFrame) -> go.Figure:
    """
    Plot slippage decoder coverage.

    Parameters
    ----------
    summary:
        Strategy-level slippage coverage summary.
    event_level:
        Event-level slippage coverage dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Two-panel coverage figure.

    Notes
    -----
    When no finite calldata slippage is decoded, the figure still records that
    result explicitly instead of plotting a slippage distribution from empty
    data.

    Examples
    --------
    >>> plot_slippage_coverage(pd.DataFrame({"strategy": ["Classical"], "event_any_finite_slippage_share": [0.0], "event_all_finite_slippage_share": [0.0], "finite_unique_tx_coverage": [0.0], "unique_victim_txs": [1], "decoded_unique_txs": [0], "finite_slippage_unique_txs": [0]}), pd.DataFrame({"mean_slippage_bps": []}))  # doctest: +SKIP
    """
    require_columns(
        summary,
        [
            "strategy",
            "event_any_finite_slippage_share",
            "event_all_finite_slippage_share",
            "finite_unique_tx_coverage",
            "unique_victim_txs",
            "decoded_unique_txs",
            "finite_slippage_unique_txs",
        ],
        label="slippage summary",
    )
    strategies = ordered_strategies(summary)
    work = summary.set_index("strategy").reindex(strategies).reset_index()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Coverage rates", "Victim transaction counts"),
        horizontal_spacing=0.13,
    )
    rate_specs = [
        ("Any finite slippage in event", "event_any_finite_slippage_share", "#1f77b4"),
        ("All victim tx finite", "event_all_finite_slippage_share", "#2ca02c"),
        ("Unique tx finite coverage", "finite_unique_tx_coverage", "#d62728"),
    ]
    for label, column, color in rate_specs:
        y = as_numeric(work[column]).fillna(0.0)
        fig.add_trace(
            go.Bar(
                x=work["strategy"],
                y=y,
                name=label,
                marker_color=color,
                text=[f"{value:.0%}" for value in y],
                textposition="outside",
                hovertemplate=f"{label}<br>strategy=%{{x}}<br>rate=%{{y:.1%}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    count_specs = [
        ("Unique victim tx", "unique_victim_txs", "#636efa"),
        ("Decoded tx", "decoded_unique_txs", "#00cc96"),
        ("Finite slippage tx", "finite_slippage_unique_txs", "#ef553b"),
    ]
    for label, column, color in count_specs:
        fig.add_trace(
            go.Bar(
                x=work["strategy"],
                y=as_numeric(work[column]).fillna(0.0),
                name=label,
                marker_color=color,
                hovertemplate=f"{label}<br>strategy=%{{x}}<br>count=%{{y:.0f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    finite_slippage = pd.Series(dtype=float)
    if "mean_slippage_bps" in event_level.columns:
        finite_slippage = as_numeric(event_level["mean_slippage_bps"]).dropna()
    if finite_slippage.empty:
        fig.add_annotation(
            text="No finite calldata slippage decoded in current inputs",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.17,
            showarrow=False,
            font=dict(size=12, color="#555555"),
        )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Strategy", row=1, col=1)
    fig.update_yaxes(title_text="Coverage rate", tickformat=".0%", range=[0, 1.05], row=1, col=1)
    fig.update_xaxes(title_text="Strategy", row=1, col=2)
    fig.update_yaxes(title_text="Unique victim transactions", row=1, col=2)
    return apply_common_layout(fig, title="Slippage calldata coverage")


def plot_complete_parameter_comparison(complete: pd.DataFrame) -> go.Figure:
    """
    Plot profit diagnostics restricted to events with complete parameters.

    Parameters
    ----------
    complete:
        Complete-parameter comparison dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Two-panel figure comparing realized profit with (i) the observed-parameter
        point prediction and (ii) the decoded-slippage-aware theoretical ceiling.

    Notes
    -----
    The subset requires finite decoded calldata slippage for every victim
    transaction in the event.  The right panel uses event-level gamma; for JIT
    and reverse back-run rows this ceiling coincides with the non-slippage
    theoretical value because the model has no front-run slippage cap there.
    """
    require_columns(
        complete,
        [
            "strategy",
            "complete_parameters",
            "realized_profit_per_x0",
            "point_theory_profit_per_x0",
            "gamma_ceiling_profit_per_x0",
            "gamma_feasible_observed_params",
            "bundle_key",
        ],
        label="complete-parameter comparison",
    )
    work = complete.loc[complete["complete_parameters"].astype(bool)].copy()
    work = finite_rows(
        work,
        [
            "realized_profit_per_x0",
            "point_theory_profit_per_x0",
            "gamma_ceiling_profit_per_x0",
        ],
    )
    strategies = ordered_strategies(work)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Observed bundle parameters",
            "Decoded-slippage-aware ceiling",
        ),
        horizontal_spacing=0.12,
    )

    def add_panel(x_col: str, col: int, x_title: str) -> None:
        for strategy in strategies:
            data = work.loc[work["strategy"].eq(strategy)]
            if data.empty:
                continue
            feasible_text = data["gamma_feasible_observed_params"].astype(str)
            custom = np.stack([data["bundle_key"].astype(str), feasible_text], axis=-1)
            fig.add_trace(
                go.Scattergl(
                    x=data[x_col],
                    y=data["realized_profit_per_x0"],
                    mode="markers",
                    name=strategy,
                    legendgroup=strategy,
                    showlegend=(col == 1),
                    marker=dict(
                        color=STRATEGY_COLORS.get(strategy, "#555555"),
                        size=6,
                        opacity=0.58,
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "strategy=%{fullData.name}<br>"
                        "theory=%{x:.3e}<br>"
                        "realized=%{y:.3e}<br>"
                        "gamma-feasible=%{customdata[1]}<br>"
                        "bundle=%{customdata[0]}<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        values = pd.concat([work[x_col], work["realized_profit_per_x0"]])
        lo = float(values.min())
        hi = float(values.max())
        pad = 0.05 * max(abs(lo), abs(hi), 1e-12)
        fig.add_trace(
            go.Scatter(
                x=[lo - pad, hi + pad],
                y=[lo - pad, hi + pad],
                mode="lines",
                line=dict(color="#222222", dash="dash"),
                name="y = x",
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text=x_title, row=1, col=col)
        fig.update_yaxes(title_text="Realized gross profit per x0", row=1, col=col)

    add_panel("point_theory_profit_per_x0", 1, "Observed-parameter theory per x0")
    add_panel("gamma_ceiling_profit_per_x0", 2, "Gamma-aware ceiling per x0")
    return apply_common_layout(fig, title="Complete-parameter profit comparison")


def plot_complete_parameter_net_profit(complete_net: pd.DataFrame) -> go.Figure:
    """
    Plot after-gas profit diagnostics on the complete slippage-and-gas subset.

    Parameters
    ----------
    complete_net:
        Complete-parameter net-profit dataframe.

    Returns
    -------
    plotly.graph_objects.Figure
        Two-panel figure comparing realized gas-only net profit with the
        observed-parameter and decoded-slippage-aware gas-adjusted benchmarks.

    Notes
    -----
    The same observed gas cost is subtracted from realized and theoretical
    profits. This figure therefore asks whether the single-tick formulas remain
    informative for event-level net viability after the actual gas paid is
    included.
    """
    require_columns(
        complete_net,
        [
            "strategy",
            "complete_slippage_gas",
            "realized_net_per_x0",
            "point_theory_net_per_x0",
            "gamma_ceiling_net_per_x0",
            "gamma_event_min",
            "bundle_key",
        ],
        label="complete-parameter net comparison",
    )
    work = complete_net.loc[complete_net["complete_slippage_gas"].astype(bool)].copy()
    work = finite_rows(
        work,
        [
            "realized_net_per_x0",
            "point_theory_net_per_x0",
            "gamma_ceiling_net_per_x0",
            "gamma_event_min",
        ],
    )
    strategies = ordered_strategies(work)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Observed parameters after gas",
            "Decoded-slippage ceiling after gas",
        ),
        horizontal_spacing=0.12,
    )

    def add_panel(x_col: str, col: int, x_title: str) -> None:
        for strategy in strategies:
            data = work.loc[work["strategy"].eq(strategy)]
            if data.empty:
                continue
            custom = np.stack(
                [
                    data["bundle_key"].astype(str),
                    data["gamma_event_min"].map(lambda value: f"{float(value):.4g}"),
                ],
                axis=-1,
            )
            fig.add_trace(
                go.Scattergl(
                    x=data[x_col],
                    y=data["realized_net_per_x0"],
                    mode="markers",
                    name=strategy,
                    legendgroup=strategy,
                    showlegend=(col == 1),
                    marker=dict(
                        color=STRATEGY_COLORS.get(strategy, "#555555"),
                        size=6,
                        opacity=0.58,
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "strategy=%{fullData.name}<br>"
                        "theory net=%{x:.3e}<br>"
                        "realized net=%{y:.3e}<br>"
                        "gamma_min=%{customdata[1]}<br>"
                        "bundle=%{customdata[0]}<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        values = pd.concat([work[x_col], work["realized_net_per_x0"]])
        lo = float(values.min())
        hi = float(values.max())
        pad = 0.05 * max(abs(lo), abs(hi), 1e-12)
        fig.add_trace(
            go.Scatter(
                x=[lo - pad, hi + pad],
                y=[lo - pad, hi + pad],
                mode="lines",
                line=dict(color="#222222", dash="dash"),
                name="y = x",
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        fig.add_hline(y=0.0, line_dash="dot", line_color="#555555", row=1, col=col)
        fig.add_vline(x=0.0, line_dash="dot", line_color="#555555", row=1, col=col)
        fig.update_xaxes(title_text=x_title, row=1, col=col)
        fig.update_yaxes(title_text="Realized net profit per x0", row=1, col=col)

    add_panel("point_theory_net_per_x0", 1, "Observed-parameter net theory per x0")
    add_panel("gamma_ceiling_net_per_x0", 2, "Gamma-aware net ceiling per x0")
    return apply_common_layout(fig, title="Complete-parameter gas-adjusted profit comparison")


def file_sha256(path: Path) -> str:
    """
    Compute a SHA-256 digest for a file.

    Parameters
    ----------
    path:
        File to hash.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest.

    Notes
    -----
    Hashes in ``meta.json`` make it clear which exact CSVs generated a figure
    set.

    Examples
    --------
    >>> file_sha256(Path("x.csv"))  # doctest: +SKIP
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    """
    Return the current git commit when available.

    Parameters
    ----------
    None

    Returns
    -------
    str or None
        Short commit hash, or None if git metadata is unavailable.

    Notes
    -----
    The worktree may be dirty.  This metadata is only a reproducibility hint,
    not a claim that the output is from a clean commit.

    Examples
    --------
    >>> git_commit()  # doctest: +SKIP
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def write_figure(
    fig: go.Figure,
    *,
    name: str,
    outdir: Path,
    paper_dir: Path | None,
    width: int,
    height: int,
    scale: float,
) -> dict[str, str]:
    """
    Write one Plotly figure to HTML, PNG, PDF, and optional paper PDF.

    Parameters
    ----------
    fig:
        Figure to export.
    name:
        File stem without extension.
    outdir:
        Base output directory.  Subdirectories ``html``, ``png``, and ``pdf``
        are created underneath it.
    paper_dir:
        Optional directory for a paper-ready PDF copy.  Pass None to disable.
    width:
        Static export width in pixels.
    height:
        Static export height in pixels.
    scale:
        Static export scale factor.

    Returns
    -------
    dict[str, str]
        Mapping from artifact kind to path.

    Notes
    -----
    Static export errors are raised.  This is intentional because the user asked
    for images, not just interactive HTML.

    Examples
    --------
    >>> write_figure(go.Figure(), name="demo", outdir=Path("/tmp/demo"), paper_dir=None, width=400, height=300, scale=1)  # doctest: +SKIP
    """
    html_dir = outdir / "html"
    png_dir = outdir / "png"
    pdf_dir = outdir / "pdf"
    for directory in [html_dir, png_dir, pdf_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    paths = {
        "html": html_dir / f"{name}.html",
        "png": png_dir / f"{name}.png",
        "pdf": pdf_dir / f"{name}.pdf",
    }
    fig.write_html(paths["html"], include_plotlyjs="cdn", full_html=True)
    pio.write_image(fig, paths["png"], width=width, height=height, scale=scale)
    pio.write_image(fig, paths["pdf"], width=width, height=height, scale=scale)

    result = {key: str(value) for key, value in paths.items()}
    if paper_dir is not None:
        paper_dir.mkdir(parents=True, exist_ok=True)
        paper_path = paper_dir / f"{name}.pdf"
        pio.write_image(fig, paper_path, width=width, height=height, scale=scale)
        result["paper_pdf"] = str(paper_path)
    return result


def write_summary_tables(outdir: Path, *, gas: pd.DataFrame, tick: pd.DataFrame, alpha: pd.DataFrame) -> list[Path]:
    """
    Write small CSV tables used to audit the figures.

    Parameters
    ----------
    outdir:
        Figure report directory.
    gas:
        Gas-only net profit dataframe.
    tick:
        Tick-crossing diagnostics dataframe.
    alpha:
        Alpha distribution dataframe.

    Returns
    -------
    list[pathlib.Path]
        Table paths written by the function.

    Notes
    -----
    These tables are not replacements for the event-level CSVs.  They are
    compact summaries that make visual claims easier to check.

    Examples
    --------
    >>> write_summary_tables(Path("/tmp/x"), gas=pd.DataFrame(), tick=pd.DataFrame(), alpha=pd.DataFrame())  # doctest: +SKIP
    """
    table_dir = outdir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if not alpha.empty:
        alpha_summary = (
            finite_rows(alpha, ["alpha"])
            .groupby("strategy")["alpha"]
            .quantile([0.5, 0.75, 0.9, 0.95, 0.99])
            .unstack()
            .rename(columns={0.5: "p50", 0.75: "p75", 0.9: "p90", 0.95: "p95", 0.99: "p99"})
            .reset_index()
        )
        path = table_dir / "alpha_quantiles_by_strategy.csv"
        alpha_summary.to_csv(path, index=False)
        written.append(path)

    if not gas.empty:
        gas_work = gas.loc[gas["complete_gas"].astype(bool)].copy()
        gas_work = finite_rows(gas_work, ["gross_profit_per_x0", "gas_cost_per_x0", "net_profit_per_x0"])
        gas_summary = (
            gas_work.groupby("strategy")
            .agg(
                n_events=("net_profit_per_x0", "size"),
                gross_median=("gross_profit_per_x0", "median"),
                gas_cost_median=("gas_cost_per_x0", "median"),
                net_median=("net_profit_per_x0", "median"),
                net_positive_share=("net_profit_per_x0", lambda values: float((values > 0.0).mean())),
            )
            .reset_index()
        )
        path = table_dir / "gas_summary_by_strategy.csv"
        gas_summary.to_csv(path, index=False)
        written.append(path)

    if not tick.empty:
        tick_summary = (
            tick.assign(n=1)
            .groupby(["strategy", "tick_crossing_class"], as_index=False)
            .agg(
                n_events=("n", "sum"),
                median_abs_residual_per_x0=("point1_abs_residual_per_x0", "median"),
            )
        )
        path = table_dir / "tick_crossing_summary_by_strategy.csv"
        tick_summary.to_csv(path, index=False)
        written.append(path)

    return written


def main() -> None:
    """
    Build all Section 3 extension figures.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Writes figure artifacts, summary tables, and metadata.

    Notes
    -----
    The script deliberately reads existing outputs only.  It does not create new
    empirical event-level CSVs and does not modify the paper text.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    """
    args = parse_args()
    paper_dir = None if str(args.paper_dir).lower() == "none" else args.paper_dir

    inputs = {
        "alpha": args.alpha,
        "event_level": args.event_level,
        "gas": args.gas,
        "tick": args.tick,
        "slippage_summary": args.slippage_summary,
        "slippage_event": args.slippage_event,
        "complete_comparison": args.complete_comparison,
        "complete_net": args.complete_net,
    }
    alpha = read_csv_checked(args.alpha, ["strategy", "alpha", "log10_alpha"])
    event_level = read_csv_checked(
        args.event_level,
        [
            "strategy",
            "comparable",
            "sigma_gross",
            "realized_profit_per_x0",
            "theory_profit_per_x0",
            "residual_per_x0",
        ],
    )
    gas = read_csv_checked(
        args.gas,
        ["strategy", "complete_gas", "gross_profit_per_x0", "gas_cost_per_x0", "net_profit_per_x0"],
    )
    tick = read_csv_checked(
        args.tick,
        ["strategy", "tick_crossing_class", "point1_abs_residual_per_x0"],
    )
    slippage_summary = read_csv_checked(
        args.slippage_summary,
        [
            "strategy",
            "event_any_finite_slippage_share",
            "event_all_finite_slippage_share",
            "finite_unique_tx_coverage",
            "unique_victim_txs",
            "decoded_unique_txs",
            "finite_slippage_unique_txs",
        ],
    )
    slippage_event = read_csv_checked(args.slippage_event, ["strategy"])
    complete_comparison = read_csv_checked(
        args.complete_comparison,
        [
            "strategy",
            "complete_parameters",
            "realized_profit_per_x0",
            "point_theory_profit_per_x0",
            "gamma_ceiling_profit_per_x0",
            "gamma_feasible_observed_params",
            "bundle_key",
        ],
    )
    complete_net = read_csv_checked(
        args.complete_net,
        [
            "strategy",
            "complete_slippage_gas",
            "realized_net_per_x0",
            "point_theory_net_per_x0",
            "gamma_ceiling_net_per_x0",
            "gamma_event_min",
            "bundle_key",
        ],
    )

    figures = {
        "section3_ext_alpha_distribution": plot_alpha_distribution(alpha),
        "section3_ext_theory_vs_realized": plot_theory_vs_realized(event_level),
        "section3_ext_residuals_by_sigma": plot_residuals_by_sigma(event_level),
        "section3_ext_gas_net_profit": plot_gas_net_profit(gas),
        "section3_ext_tick_crossing_diagnostics": plot_tick_crossing(tick),
        "section3_ext_slippage_coverage": plot_slippage_coverage(slippage_summary, slippage_event),
        "section3_ext_complete_parameter_comparison": plot_complete_parameter_comparison(complete_comparison),
        "section3_ext_complete_parameter_net_profit": plot_complete_parameter_net_profit(complete_net),
    }

    args.outdir.mkdir(parents=True, exist_ok=True)
    figure_paths = {
        name: write_figure(
            fig,
            name=name,
            outdir=args.outdir,
            paper_dir=paper_dir,
            width=args.width,
            height=args.height,
            scale=args.scale,
        )
        for name, fig in figures.items()
    }
    table_paths = write_summary_tables(args.outdir, gas=gas, tick=tick, alpha=alpha)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "inputs": {
            key: {
                "path": str(path),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for key, path in inputs.items()
        },
        "figures": figure_paths,
        "tables": [str(path) for path in table_paths],
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "plotly": plotly.__version__,
        },
    }
    meta_path = args.outdir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote {len(figure_paths)} figures under {args.outdir}")
    for name, paths in figure_paths.items():
        print(f"{name}:")
        for kind, path in paths.items():
            print(f"  {kind}: {path}")
    print(f"Wrote metadata: {meta_path}")
    if table_paths:
        print("Wrote summary tables:")
        for path in table_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
