#!/usr/bin/env python3
"""Build a rank plot of top MEV attacker addresses for the paper.

The plot aggregates the same strategy samples used in the empirical profit
histograms: pure JIT rows, classical and JIT-sandwich rows, and reverse
back-runs restricted to ``reverse_label == 'candidate'``. Attackers are ranked
by aggregate observed gross profit in USDC. The plotted prefix is the smallest
set of positive-profit addresses whose cumulative profit reaches the requested
share, 70% by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
MEV_OUT_DIR = REPO_ROOT / "mev_out"
PAPER_FIGURE_DIR = REPO_ROOT / "paper" / "figures_st_app"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Create a top-attacker rank plot from MEV tidy outputs."
    )
    parser.add_argument(
        "--in-jit",
        type=Path,
        default=MEV_OUT_DIR / "jit_cycles_tidy_5.csv",
        help="Pure JIT tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--in-sand",
        type=Path,
        default=MEV_OUT_DIR / "sandwich_attacks_tidy_5.csv",
        help="Sandwich/JIT-sandwich tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--in-backrun",
        type=Path,
        default=MEV_OUT_DIR / "reverse_backruns_tidy_5.csv",
        help="Reverse back-run tidy CSV produced by scripts/mev_collect.py.",
    )
    parser.add_argument(
        "--share",
        type=float,
        default=0.70,
        help="Cumulative positive aggregate profit share to plot.",
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=MEV_OUT_DIR / "top_attackers_rank_70pct.pdf",
        help="Output PDF path for the rank plot.",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=MEV_OUT_DIR / "top_attackers_rank_70pct.png",
        help="Output PNG path for quick visual inspection.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=MEV_OUT_DIR / "top_attackers_rank_70pct.csv",
        help="Output CSV path for the plotted address-level summary.",
    )
    parser.add_argument(
        "--paper-pdf",
        type=Path,
        default=PAPER_FIGURE_DIR / "top_attackers_rank_70pct.pdf",
        help="Optional paper-local PDF copy. Use 'none' to disable.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: list[str], dataset_name: str) -> None:
    """Raise a clear error if a CSV is missing required columns."""

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def load_attacker_rows(jit_path: Path, sand_path: Path, backrun_path: Path) -> pd.DataFrame:
    """Return event-level attacker/profit rows used for the rank plot."""

    jit_columns = ["origin", "pattern_type", "profit_total_usdc"]
    jit = pd.read_csv(jit_path, usecols=jit_columns)
    require_columns(jit, jit_columns, str(jit_path))
    jit_rows = jit.loc[jit["pattern_type"].eq("Pure JIT"), ["origin", "profit_total_usdc"]].copy()
    jit_rows = jit_rows.rename(columns={"origin": "attacker", "profit_total_usdc": "profit_usdc"})
    jit_rows["strategy"] = "Pure JIT"

    sandwich_columns = ["origin", "pattern_type", "profit_usdc"]
    sandwich = pd.read_csv(sand_path, usecols=sandwich_columns)
    require_columns(sandwich, sandwich_columns, str(sand_path))
    sandwich_rows = sandwich.loc[
        sandwich["pattern_type"].isin(["Classical", "JIT-Sandwich"]),
        ["origin", "pattern_type", "profit_usdc"],
    ].copy()
    sandwich_rows = sandwich_rows.rename(columns={"origin": "attacker"})
    sandwich_rows["strategy"] = sandwich_rows["pattern_type"].replace(
        {"Classical": "Classical sandwich", "JIT-Sandwich": "JIT-sandwich"}
    )
    sandwich_rows = sandwich_rows[["attacker", "strategy", "profit_usdc"]]

    backrun_columns = ["arb_origin", "reverse_label", "profit_obs_usdc"]
    backrun = pd.read_csv(backrun_path, usecols=backrun_columns)
    require_columns(backrun, backrun_columns, str(backrun_path))
    backrun_rows = backrun.loc[
        backrun["reverse_label"].eq("candidate"), ["arb_origin", "profit_obs_usdc"]
    ].copy()
    backrun_rows = backrun_rows.rename(
        columns={"arb_origin": "attacker", "profit_obs_usdc": "profit_usdc"}
    )
    backrun_rows["strategy"] = "Candidate back-run"

    rows = pd.concat([jit_rows, sandwich_rows, backrun_rows], ignore_index=True)
    rows["attacker"] = rows["attacker"].astype(str).str.lower()
    rows["profit_usdc"] = pd.to_numeric(rows["profit_usdc"], errors="coerce")
    rows = rows.dropna(subset=["attacker", "profit_usdc"])
    rows = rows[rows["attacker"].str.startswith("0x")]
    return rows


def build_rank_summary(rows: pd.DataFrame, share: float) -> pd.DataFrame:
    """Aggregate attacker profits and keep the prefix reaching ``share``."""

    if not (0 < share <= 1):
        raise ValueError("--share must be in (0, 1].")

    grouped = (
        rows.groupby("attacker", as_index=False)
        .agg(
            total_profit_usdc=("profit_usdc", "sum"),
            detected_events=("profit_usdc", "size"),
            positive_events=("profit_usdc", lambda x: int((x > 0).sum())),
            strategies=("strategy", lambda x: "; ".join(sorted(set(map(str, x))))),
        )
        .sort_values("total_profit_usdc", ascending=False)
        .reset_index(drop=True)
    )
    grouped = grouped[grouped["total_profit_usdc"] > 0].copy()
    if grouped.empty:
        raise ValueError("No positive-profit attacker aggregates are available.")

    total_positive_profit = float(grouped["total_profit_usdc"].sum())
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    grouped["cumulative_profit_usdc"] = grouped["total_profit_usdc"].cumsum()
    grouped["cumulative_share"] = grouped["cumulative_profit_usdc"] / total_positive_profit
    grouped["total_positive_profit_usdc"] = total_positive_profit
    cutoff_index = int(np.searchsorted(grouped["cumulative_share"].to_numpy(), share, side="left"))
    return grouped.iloc[: cutoff_index + 1].copy()


def short_address(address: str) -> str:
    """Compact an Ethereum address for dense axis labels."""

    if len(address) <= 14:
        return address
    return f"{address[:6]}...{address[-4:]}"


def plot_rank(summary: pd.DataFrame, share: float, out_pdf: Path, out_png: Path) -> None:
    """Write the rank plot as PDF and PNG."""

    x = np.arange(len(summary))
    profits_k = summary["total_profit_usdc"].to_numpy(dtype=float) / 1_000.0
    cumulative_pct = summary["cumulative_share"].to_numpy(dtype=float) * 100.0
    labels = [short_address(address) for address in summary["attacker"]]

    fig, ax_profit = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    ax_profit.bar(x, profits_k, color="#2563eb", alpha=0.82, edgecolor="white", linewidth=0.35)
    ax_profit.set_ylabel("Aggregate gross profit (USDC k)", fontsize=10)
    ax_profit.set_xlabel("Attacker address", fontsize=10)
    ax_profit.set_xticks(x)
    ax_profit.set_xticklabels(labels, rotation=90, ha="center", fontsize=7)
    ax_profit.tick_params(axis="y", labelsize=8)
    ax_profit.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax_cum = ax_profit.twinx()
    ax_cum.plot(x, cumulative_pct, color="#dc2626", marker="o", markersize=2.8, linewidth=1.1)
    ax_cum.axhline(share * 100.0, color="#7f1d1d", linestyle="--", linewidth=0.8, alpha=0.8)
    ax_cum.set_ylabel("Cumulative share of positive aggregate profit (%)", fontsize=10)
    ax_cum.set_ylim(0, min(100, max(75, cumulative_pct.max() + 4)))
    ax_cum.tick_params(axis="y", labelsize=8)

    plotted_share = float(summary["cumulative_share"].iloc[-1]) * 100.0
    fig.suptitle(
        f"Top attacker addresses reaching {share:.0%} of detected aggregate profit "
        f"(n={len(summary)}, share={plotted_share:.2f}%)",
        fontsize=11,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {
        "Title": "Top MEV attacker address rank plot",
        "Author": "Hermes Agent",
        "Subject": "Address-level aggregate detected MEV profits",
        "Keywords": "MEV, attackers, rank plot, Uniswap v3",
        "CreationDate": None,
        "ModDate": None,
    }
    fig.savefig(out_pdf, bbox_inches="tight", metadata=pdf_metadata)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Build summary CSV and plot artifacts."""

    args = parse_args()
    rows = load_attacker_rows(args.in_jit, args.in_sand, args.in_backrun)
    summary = build_rank_summary(rows, args.share)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False)
    plot_rank(summary, args.share, args.out_pdf, args.out_png)

    if str(args.paper_pdf).lower() != "none":
        args.paper_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out_pdf, args.paper_pdf)

    print(f"Wrote attacker rank summary to {args.summary}")
    print(f"Wrote attacker rank PDF to {args.out_pdf}")
    print(f"Wrote attacker rank PNG to {args.out_png}")
    if str(args.paper_pdf).lower() != "none":
        print(f"Copied paper PDF to {args.paper_pdf}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
