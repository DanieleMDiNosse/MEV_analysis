#!/usr/bin/env python3
"""Build empirical MEV profit-distribution histograms for the paper.

The script reads the tidy outputs produced by ``scripts/mev_collect.py`` and
writes a four-panel histogram plus a compact summary table.  Back-runs are
restricted to rows labelled ``reverse_label == 'candidate'`` because that label
is reserved for the stricter high-confidence atomic reverse-backrun subset; raw
opposite-side adjacency rows can include off-target or unprofitable noise.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mev_pipeline.paths import MEV_OUT_DIR, REPO_ROOT, discover_tidy_path
from mev_pipeline.validation import require_columns


@dataclass(frozen=True)
class ProfitSample:
    """A named empirical profit sample used in the figure and summary table."""

    strategy: str
    source_file: Path
    sample_rule: str
    profit_usdc: pd.Series
    color: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Create empirical MEV profit-distribution histograms."
    )
    parser.add_argument(
        "--in-jit",
        type=Path,
        default=discover_tidy_path(MEV_OUT_DIR, "jit_cycles_tidy", fee_value=5.0),
        help="Pure JIT tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--in-sand",
        type=Path,
        default=discover_tidy_path(MEV_OUT_DIR, "sandwich_attacks_tidy", fee_value=5.0),
        help="Sandwich/JIT-sandwich tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--in-backrun",
        type=Path,
        default=discover_tidy_path(MEV_OUT_DIR, "reverse_backruns_tidy", fee_value=5.0),
        help="Reverse back-run tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=MEV_OUT_DIR / "profit_distribution_histograms.pdf",
        help="Output PDF path for the histogram figure.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=MEV_OUT_DIR / "profit_distribution_histograms.png",
        help="Output PNG path for the histogram figure.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=MEV_OUT_DIR / "profit_distribution_summary.csv",
        help="Output CSV path for summary statistics.",
    )
    parser.add_argument(
        "--paper-pdf",
        type=Path,
        default=REPO_ROOT / "paper" / "figures_st_app" / "profit_distribution_histograms.pdf",
        help="Optional paper-local PDF copy. Use 'none' to disable.",
    )
    return parser.parse_args()


def read_csv_checked(path: Path, columns: Iterable[str]) -> pd.DataFrame:
    """Read a CSV and verify that required columns are present."""

    df = pd.read_csv(path)
    require_columns(df, columns, dataset_name=str(path))
    return df


def numeric_profit(series: pd.Series) -> pd.Series:
    """Return finite numeric profit observations in USDC."""

    out = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out.dropna()


def load_samples(jit_path: Path, sand_path: Path, backrun_path: Path) -> list[ProfitSample]:
    """Load and partition profit samples by empirical MEV strategy."""

    jit = read_csv_checked(jit_path, ["pattern_type", "profit_total_usdc"])
    sandwich = read_csv_checked(sand_path, ["pattern_type", "profit_usdc"])
    backrun = read_csv_checked(backrun_path, ["reverse_label", "profit_obs_usdc"])

    return [
        ProfitSample(
            strategy="Pure JIT",
            source_file=jit_path,
            sample_rule="pattern_type == Pure JIT",
            profit_usdc=numeric_profit(
                jit.loc[jit["pattern_type"].eq("Pure JIT"), "profit_total_usdc"]
            ),
            color="#1f77b4",
        ),
        ProfitSample(
            strategy="Classical sandwich",
            source_file=sand_path,
            sample_rule="pattern_type == Classical",
            profit_usdc=numeric_profit(
                sandwich.loc[sandwich["pattern_type"].eq("Classical"), "profit_usdc"]
            ),
            color="#2ca02c",
        ),
        ProfitSample(
            strategy="JIT-sandwich",
            source_file=sand_path,
            sample_rule="pattern_type == JIT-Sandwich",
            profit_usdc=numeric_profit(
                sandwich.loc[sandwich["pattern_type"].eq("JIT-Sandwich"), "profit_usdc"]
            ),
            color="#d62728",
        ),
        ProfitSample(
            strategy="Back-run candidates",
            source_file=backrun_path,
            sample_rule="reverse_label == candidate",
            profit_usdc=numeric_profit(
                backrun.loc[backrun["reverse_label"].eq("candidate"), "profit_obs_usdc"]
            ),
            color="#9467bd",
        ),
    ]


def signed_log10_usdc(values: pd.Series | np.ndarray) -> np.ndarray:
    """Map signed USD profits to sign(x) * log10(1 + |x|)."""

    arr = np.asarray(values, dtype=float)
    return np.sign(arr) * np.log10(1.0 + np.abs(arr))


def short_money_label(value: float) -> str:
    """Format a dollar tick label compactly for the signed-log histogram axis."""

    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    abs_value = abs(value)
    if abs_value >= 1_000_000:
        label = f"{abs_value / 1_000_000:g}m"
    elif abs_value >= 1_000:
        label = f"{abs_value / 1_000:g}k"
    else:
        label = f"{abs_value:g}"
    return f"{sign}{label}"


def build_summary(samples: list[ProfitSample]) -> pd.DataFrame:
    """Compute empirical summary statistics for each strategy sample."""

    rows: list[dict[str, object]] = []
    for sample in samples:
        s = sample.profit_usdc
        rows.append(
            {
                "strategy": sample.strategy,
                "source_file": sample.source_file.name,
                "sample_rule": sample.sample_rule,
                "n": int(s.size),
                "positive_n": int((s > 0).sum()),
                "positive_share": float((s > 0).mean()) if s.size else np.nan,
                "total_profit_usdc": float(s.sum()) if s.size else np.nan,
                "mean_profit_usdc": float(s.mean()) if s.size else np.nan,
                "min_profit_usdc": float(s.min()) if s.size else np.nan,
                "p05_profit_usdc": float(s.quantile(0.05)) if s.size else np.nan,
                "p25_profit_usdc": float(s.quantile(0.25)) if s.size else np.nan,
                "median_profit_usdc": float(s.median()) if s.size else np.nan,
                "p75_profit_usdc": float(s.quantile(0.75)) if s.size else np.nan,
                "p95_profit_usdc": float(s.quantile(0.95)) if s.size else np.nan,
                "p99_profit_usdc": float(s.quantile(0.99)) if s.size else np.nan,
                "max_profit_usdc": float(s.max()) if s.size else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_histograms(samples: list[ProfitSample], out_pdf: Path, out_png: Path) -> None:
    """Write a four-panel signed-log histogram figure."""

    tick_values = np.array(
        [-100_000, -10_000, -1_000, -100, -10, 0, 10, 100, 1_000, 10_000, 100_000],
        dtype=float,
    )
    tick_positions = signed_log10_usdc(tick_values)
    bin_edges = np.linspace(-5.5, 5.5, 75)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
    for ax, sample in zip(axes.ravel(), samples):
        transformed = signed_log10_usdc(sample.profit_usdc)
        ax.hist(transformed, bins=bin_edges, color=sample.color, alpha=0.82, edgecolor="white", linewidth=0.25)
        median = float(sample.profit_usdc.median()) if sample.profit_usdc.size else np.nan
        ax.axvline(signed_log10_usdc(np.array([median]))[0], color="black", linestyle="--", linewidth=0.9)
        ax.set_title(
            f"{sample.strategy}\n"
            f"n={sample.profit_usdc.size:,}, median={median:,.2f} USDC",
            fontsize=9,
        )
        ax.set_xlim(-5.5, 5.5)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([short_money_label(v) for v in tick_values], rotation=35, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_ylabel("Events", fontsize=8)

    fig.supxlabel("Gross empirical profit in USDC (signed log scale)", fontsize=9)
    fig.suptitle("Distribution of detected MEV profits by strategy", fontsize=11)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {
        "Title": "Empirical MEV profit distributions",
        "Author": "Hermes Agent",
        "Subject": "Strategy-level gross profit histograms",
        "Keywords": "MEV, profits, histograms, Uniswap v3",
        "CreationDate": None,
        "ModDate": None,
    }
    fig.savefig(out_pdf, bbox_inches="tight", metadata=pdf_metadata)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load samples, write summary statistics, and export figures."""

    args = parse_args()
    samples = load_samples(args.in_jit, args.in_sand, args.in_backrun)
    summary = build_summary(samples)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False)
    plot_histograms(samples, args.out_pdf, args.out_png)

    if str(args.paper_pdf).lower() != "none":
        args.paper_pdf.parent.mkdir(parents=True, exist_ok=True)
        args.paper_pdf.write_bytes(args.out_pdf.read_bytes())

    print(f"Wrote summary to {args.summary}")
    print(f"Wrote histogram PDF to {args.out_pdf}")
    print(f"Wrote histogram PNG to {args.out_png}")
    if str(args.paper_pdf).lower() != "none":
        print(f"Copied paper PDF to {args.paper_pdf}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
