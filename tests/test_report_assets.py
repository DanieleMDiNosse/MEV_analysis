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
