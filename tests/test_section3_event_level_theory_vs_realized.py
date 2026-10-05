from __future__ import annotations

from pathlib import Path

import pandas as pd

from section3_event_level_theory_vs_realized import (
    OUTPUT_COLUMNS,
    build_reverse_backrun_rows,
    count_matching_self_funded_classical,
    validate_event_level_output,
)


def _reverse_row(label: str, idx: int) -> dict[str, object]:
    return {
        "block_number": idx,
        "pattern_type": "ReverseBackrun",
        "arb_origin": f"0xarb{idx}",
        "victim_tx": f"0xvictim{idx}",
        "back_tx": f"0xback{idx}",
        "victim_dir": "x2y",
        "sigma_gross": 0.01,
        "r": 0.9995,
        "x0": 1_000.0,
        "y0": 2_000.0,
        "profit_obs_token0": 0.1,
        "profit_obs_per_x0": 1e-4,
        "br_pi_star_per_x0": 1e-4,
        "viable_sigma": label != "subthreshold",
        "near_target": True,
        "reverse_label": label,
    }


def test_reverse_backrun_profit_analysis_keeps_only_candidate_rows():
    reverse = pd.DataFrame(
        [
            _reverse_row("candidate", 1),
            _reverse_row("subthreshold", 2),
            _reverse_row("no_reversion", 3),
        ]
    )

    out = build_reverse_backrun_rows(reverse, Path("reverse_backruns_tidy_5.csv"))

    assert out["reverse_label"].tolist() == ["candidate"]
    assert out["bundle_key"].tolist() == ["reverse:1:0xvictim1:0xback1"]


def test_validation_allows_invalid_sigma_on_non_comparable_rows():
    row = {column: pd.NA for column in OUTPUT_COLUMNS}
    row.update(
        {
            "bundle_key": "jit:invalid-sigma",
            "source_file": "jit_cycles_tidy_5.csv",
            "source_row": 0,
            "strategy": "Pure JIT",
            "sample": "full",
            "model_variant": "fixed_observed_alpha",
            "block_number": 1,
            "searcher": "0xsearcher",
            "victim_txs": "['0xvictim']",
            "sigma_gross": float("nan"),
            "r": 0.9995,
            "x0": 1_000.0,
            "y0": 2_000.0,
            "realized_profit_token0": 0.1,
            "realized_profit_per_x0": 1e-4,
            "theory_profit_token0": float("nan"),
            "theory_profit_per_x0": float("nan"),
            "comparable": False,
            "non_comparable_reason": "invalid_alpha_or_sigma",
            "residual_per_x0": float("nan"),
            "abs_residual_per_x0": float("nan"),
            "same_sign": False,
            "self_funded_classical": False,
        }
    )
    df = pd.DataFrame([row], columns=OUTPUT_COLUMNS)

    validate_event_level_output(
        df,
        expected_counts={"Pure JIT": 1},
        expected_self_funded_classical=0,
    )


def test_self_funded_expected_count_uses_current_sandwich_intersection():
    sandwich = pd.DataFrame(
        [
            {
                "pattern_type": "Classical",
                "block_number": 1,
                "front_tx": "0xfront1",
                "back_tx": "0xback1",
                "victim_txs": "['0xvictim1']",
            },
            {
                "pattern_type": "Classical",
                "block_number": 2,
                "front_tx": "0xfront2",
                "back_tx": "0xback2",
                "victim_txs": "['0xvictim2']",
            },
        ]
    )
    self_funded_keys = {
        "sandwich:Classical:1:0xfront1:::0xback1:0xvictim1",
        "sandwich:Classical:999:0xstale:::0xstale:0xstale",
    }

    assert count_matching_self_funded_classical(sandwich, self_funded_keys) == 1
