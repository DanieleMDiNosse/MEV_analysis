from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from mev_collect import augment_reverse_backruns, detect_reverse_backrun_in_block, resolve_schema


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_SCRIPT = REPO_ROOT / "docs" / "scripts" / "build_report_assets.py"


def _load_report_module():
    spec = importlib.util.spec_from_file_location("build_report_assets", REPORT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_minimal_tidy(
    path: Path,
    *,
    n_rows: int,
    origin_col: str,
    pattern_col: str,
    profit_col: str,
) -> None:
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        row: dict[str, object] = {
            origin_col: f"0xorigin{i % 2}",
            pattern_col: "synthetic",
            "sigma_gross": 0.001 + i * 0.0001,
            profit_col: 0.01 + i * 0.001,
        }
        # Reverse back-run summaries include optional boolean diagnostic rates.
        if origin_col == "arb_origin":
            row.update({"viable_sigma": True, "reverted": False, "near_target": True})
        rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_report_asset_builder_prefers_canonical_fee_tidy_outputs(tmp_path):
    report_assets = _load_report_module()
    mev_out = tmp_path / "mev_out"

    _write_minimal_tidy(
        mev_out / "jit_cycles_tidy.csv",
        n_rows=5,
        origin_col="origin",
        pattern_col="pattern_type",
        profit_col="profit_total_per_x0",
    )
    _write_minimal_tidy(
        mev_out / "jit_cycles_tidy_5.csv",
        n_rows=2,
        origin_col="origin",
        pattern_col="pattern_type",
        profit_col="profit_total_per_x0",
    )
    _write_minimal_tidy(
        mev_out / "sandwich_attacks_tidy.csv",
        n_rows=7,
        origin_col="origin",
        pattern_col="pattern_type",
        profit_col="profit_per_x0",
    )
    _write_minimal_tidy(
        mev_out / "sandwich_attacks_tidy_5.csv",
        n_rows=3,
        origin_col="origin",
        pattern_col="pattern_type",
        profit_col="profit_per_x0",
    )
    _write_minimal_tidy(
        mev_out / "reverse_backruns_tidy.csv",
        n_rows=4,
        origin_col="arb_origin",
        pattern_col="reverse_label",
        profit_col="profit_obs_per_x0",
    )
    _write_minimal_tidy(
        mev_out / "reverse_backruns_tidy_5.csv",
        n_rows=1,
        origin_col="arb_origin",
        pattern_col="reverse_label",
        profit_col="profit_obs_per_x0",
    )

    report_assets.build_report_assets(tmp_path)

    summary_path = tmp_path / "docs" / "assets" / "tables" / "summary_metrics.csv"
    assert b"\r\n" not in summary_path.read_bytes()
    summary = pd.read_csv(summary_path).set_index("dataset")

    expected = {
        "JIT cycles": ("mev_out/jit_cycles_tidy_5.csv", 2),
        "Sandwich attacks": ("mev_out/sandwich_attacks_tidy_5.csv", 3),
        "Reverse back-runs": ("mev_out/reverse_backruns_tidy_5.csv", 1),
    }
    for dataset, (expected_path, expected_rows) in expected.items():
        assert summary.loc[dataset, "path"] == expected_path
        assert int(summary.loc[dataset, "n_rows"]) == expected_rows

    summary_markdown = (
        tmp_path / "docs" / "assets" / "tables" / "summary_metrics.md"
    ).read_text(encoding="utf-8")
    assert "mev_out/jit_cycles_tidy_5.csv" in summary_markdown
    assert "mev_out/jit_cycles_tidy.csv" not in summary_markdown
    assert "mev_out/reverse_backruns_tidy_5.csv" in summary_markdown
    assert "mev_out/reverse_backruns_tidy.csv" not in summary_markdown


def test_reverse_backrun_tidy_output_can_be_summarized(tmp_path):
    report_assets = _load_report_module()
    q96 = float(2 ** 96)
    df = pd.DataFrame(
        [
            {
                "eventType": "Swap",
                "blockNumber": 1,
                "logIndex": 0,
                "transactionHash": "0xvictim",
                "origin": "0xvictim",
                "amount0": 100.0,
                "amount1": -90.0,
                "gasUsed": 100000.0,
                "effectiveGasPrice": 10.0,
                "L_before": 1000.0,
                "sqrt_before": q96,
                "x_before": 1000.0,
                "y_before": 1000.0,
                "liquidityAfter_event": 1000.0,
                "sqrtPriceX96_event": q96,
                "tick_event": 0,
            },
            {
                "eventType": "Swap",
                "blockNumber": 1,
                "logIndex": 1,
                "transactionHash": "0xarb",
                "origin": "0xarb",
                "amount0": -95.0,
                "amount1": 100.0,
                "gasUsed": 110000.0,
                "effectiveGasPrice": 11.0,
                "L_before": 1000.0,
                "sqrt_before": q96,
                "x_before": 1000.0,
                "y_before": 1000.0,
                "liquidityAfter_event": 1000.0,
                "sqrtPriceX96_event": q96,
                "tick_event": 0,
            },
        ]
    )

    detected = pd.DataFrame(detect_reverse_backrun_in_block(df, resolve_schema(df)))
    augmented = augment_reverse_backruns(detected, fee_bps=5.0)
    out_path = tmp_path / "reverse_backruns_tidy_5.csv"
    augmented.to_csv(out_path, index=False)

    metrics, origins, patterns = report_assets.summarize_file(
        "Reverse back-runs",
        out_path,
        origin_col="arb_origin",
        pattern_col="reverse_label",
        sigma_col="sigma_gross",
        profit_col="profit_obs_per_x0",
        extra_bool_cols=("viable_sigma", "reverted", "near_target"),
    )

    assert metrics["n_rows"] == 1
    assert origins["0xarb"] == 1
    assert sum(patterns.values()) == 1
