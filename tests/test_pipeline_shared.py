from __future__ import annotations

import math

import pandas as pd

from data_fetch import compute_running_state
from mev_pipeline.paths import discover_tidy_path
from mev_pipeline.plotting import filter_self_funded_sandwiches, prepare_sandwich_frame
from mev_pipeline.theory import (
    backrun_opt_profit_base,
    backrun_sigma_min,
    eps_max_under_slippage,
    eps_max_under_slippage_jit,
    mixed_theta_self,
    sandwich_sigma_min,
    sandwich_profit_star,
)


def test_discover_tidy_path_prefers_existing_fallback(tmp_path):
    legacy = tmp_path / "jit_cycles_tidy_5.0.csv"
    legacy.write_text("x\n", encoding="utf-8")

    discovered = discover_tidy_path(tmp_path, "jit_cycles_tidy", fee_value=5.0)

    assert discovered == legacy


def test_compute_running_state_updates_active_liquidity_and_swap_state():
    df = pd.DataFrame(
        [
            {
                "eventType": "Mint",
                "blockNumber": 1,
                "logIndex": 0,
                "tickLower": 0,
                "tickUpper": 10,
                "liquidityDelta": 5,
            },
            {
                "eventType": "Swap",
                "blockNumber": 1,
                "logIndex": 1,
                "liquidityAfter_event": 9,
                "sqrtPriceX96_event": 2 ** 96,
                "tick_event": 6,
            },
        ]
    )

    out, final_liquidity, final_sqrt, final_tick = compute_running_state(
        df,
        cur_L=1,
        cur_sqrt=2 ** 96,
        cur_tick=5,
    )

    assert int(out.loc[0, "L_before"]) == 1
    assert int(out.loc[0, "L_after"]) == 6
    assert int(out.loc[1, "L_before"]) == 6
    assert final_liquidity == 9
    assert final_sqrt == 2 ** 96
    assert final_tick == 6


def test_theory_helpers_preserve_expected_ordering():
    r = 0.9995
    sigma = 0.02
    gamma = 0.01

    sigma_min = backrun_sigma_min(r)
    eps_classic = eps_max_under_slippage(sigma, gamma, r)
    eps_jit = eps_max_under_slippage_jit(sigma, gamma, r, alpha=1.0)
    eps_star, pi_star = sandwich_profit_star(sigma, r, gamma, grid_n=32)
    br_profit_below = backrun_opt_profit_base(1.0, r, 0.0)
    sigma_min_sand = sandwich_sigma_min(0.01, r)
    theta_self = mixed_theta_self(0.01, 1.0, sigma, r)

    assert sigma_min > 0
    assert br_profit_below == 0
    assert sigma_min_sand > sigma_min
    assert theta_self > 0
    assert eps_jit >= eps_classic
    assert eps_star >= 0
    assert pi_star >= 0


def test_sandwich_profit_star_handles_unbounded_slippage_cap():
    r = 0.9995
    sigma = 0.02

    assert math.isinf(eps_max_under_slippage(sigma, 1.0, r))
    eps_star, pi_star = sandwich_profit_star(sigma, r, 1.0, grid_n=64)

    assert math.isfinite(eps_star)
    assert eps_star > 0
    assert pi_star > 0


def test_filter_self_funded_sandwiches_uses_direction_specific_borrowed_token():
    df = pd.DataFrame(
        {
            "pattern_type": ["Classical", "Classical", "Classical", "JIT-Sandwich"],
            "front_dir": ["swap_x2y", "swap_x2y", "swap_y2x", "swap_x2y"],
            "front_a0": [100, 100, 200, 100],
            "back_a0": [999, 999, 200, 999],
            "front_a1": [500, 500, 999, 500],
            "back_a1": [500, 507, 999, 500],
            "token0_decimals": [0, 0, 0, 0],
            "token1_decimals": [0, 0, 0, 0],
            "front_tx": ["keep_x2y", "drop_x2y", "keep_y2x", "drop_jit"],
        }
    )

    out = filter_self_funded_sandwiches(df)

    assert out["front_tx"].tolist() == ["keep_x2y", "keep_y2x"]


def test_prepare_sandwich_frame_marks_under_threshold_rows():
    df = pd.DataFrame(
        {
            "pattern_type": ["Classical", "Classical"],
            "sigma_gross": [0.0001, 0.01],
            "profit_per_x0": [1.0, 2.0],
            "eps_gross": [0.01, 0.01],
            "r": [0.9995, 0.9995],
            "origin": ["0x1", "0x2"],
        }
    )

    out = prepare_sandwich_frame(
        df,
        kind="classical",
        label="Classical sandwich",
        use_abs_sigma=True,
        include_origin=True,
        include_threshold=True,
    )

    assert out["under_threshold"].tolist() == [True, False]


def test_prepare_jit_sandwich_frame_uses_theta_self_threshold():
    df = pd.DataFrame(
        {
            "pattern_type": ["JIT-Sandwich", "JIT-Sandwich"],
            "sigma_gross": [0.01, 0.01],
            "profit_per_x0": [1.0, 2.0],
            "eps_gross": [0.01, 0.0001],
            "attacker_liq_share": [0.5, 0.5],
            "r": [0.9995, 0.9995],
            "origin": ["0x1", "0x2"],
        }
    )

    out = prepare_sandwich_frame(
        df,
        kind="jit-sandwich",
        label="JIT-Sandwich",
        use_abs_sigma=True,
        include_origin=True,
        include_threshold=True,
    )

    assert out["under_threshold"].tolist() == [False, True]
