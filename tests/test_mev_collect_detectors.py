from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest

from mev_collect import (
    Q96,
    REVERSE_BACKRUN_LEGACY_NEAR_TARGET_REL_TOL,
    Schema,
    augment_jit,
    augment_reverse_backruns,
    augment_sandwich,
    detect_jit_in_block,
    detect_reverse_backrun_in_block,
    detect_sandwich_in_block,
    resolve_schema,
)


def _base_row(**overrides):
    row = {
        "eventType": "Swap",
        "blockNumber": 100,
        "logIndex": 0,
        "transactionHash": "0x0",
        "origin": "0xvictim",
        "amount0": 100.0,
        "amount1": -90.0,
        "liquidityDelta": float("nan"),
        "tickLower": float("nan"),
        "tickUpper": float("nan"),
        "gasUsed": 100000.0,
        "effectiveGasPrice": 10.0,
        "L_before": 1000.0,
        "sqrt_before": float(Q96),
        "x_before": 1000.0,
        "y_before": 1000.0,
        "liquidityAfter_event": 1000.0,
        "sqrtPriceX96_event": float(Q96),
        "tick_before": 0,
        "tick_event": 0,
        "tick_after": 0,
    }
    row.update(overrides)
    return row


def _schema(df: pd.DataFrame) -> Schema:
    return resolve_schema(df)


def _sqrt_q96_for_usdc_per_weth(usdc_per_weth: float) -> float:
    """Return Uniswap sqrtPriceX96 for token0=USDC(6), token1=WETH(18)."""
    raw_token1_per_token0 = (10.0 ** 12) / usdc_per_weth
    return float(math.sqrt(raw_token1_per_token0) * Q96)


def _reserves_for_usdc_weth_price(usdc_per_weth: float, x0: float = 1_000_000_000.0) -> tuple[float, float, float]:
    sqrt_q96 = _sqrt_q96_for_usdc_per_weth(usdc_per_weth)
    raw_token1_per_token0 = (10.0 ** 12) / usdc_per_weth
    return x0, raw_token1_per_token0 * x0, sqrt_q96


def _reverse_backrun_candidate(victim_dir: str, p_back_post: float) -> dict[str, Any]:
    p0 = 2.0
    x0 = 1_000.0
    y0 = p0 * x0
    if victim_dir == "x2y":
        s0, s1 = 30.0, -59.0
        back_a0, back_a1 = -29.0, 58.0
        p_victim_post = 0.98 * p0
    else:
        s0, s1 = -15.0, 30.0
        back_a0, back_a1 = 14.0, -28.0
        p_victim_post = 1.02 * p0

    return {
        "x0": x0,
        "y0": y0,
        "victim_dir": victim_dir,
        "S_net_token0": s0,
        "S_net_token1": s1,
        "back_a0": back_a0,
        "back_a1": back_a1,
        "P_victim_pre": p0,
        "P_victim_post": p_victim_post,
        "P_back_post": p_back_post,
    }


def test_augment_reverse_backruns_uses_direction_aware_near_target():
    fee_bps = 100.0
    p0 = 2.0
    r = 1.0 - fee_bps / 10_000.0

    # Use a wider fee than the default 5 bps so the legacy 1% tolerance windows
    # around r * P0 and P0 / r do not overlap; this isolates target direction.
    df = pd.DataFrame(
        [
            _reverse_backrun_candidate("x2y", r * p0),
            _reverse_backrun_candidate("x2y", p0 / r),
            _reverse_backrun_candidate("y2x", p0 / r),
            _reverse_backrun_candidate("y2x", r * p0),
        ]
    )

    augmented = augment_reverse_backruns(df, fee_bps=fee_bps)

    assert REVERSE_BACKRUN_LEGACY_NEAR_TARGET_REL_TOL == 0.01
    assert augmented["near_target"].tolist() == [True, False, True, False]


def test_augment_reverse_backruns_uses_fee_scaled_default_target_tolerance_with_legacy_override():
    fee_bps = 5.0
    p0 = 2.0
    r = 1.0 - fee_bps / 10_000.0
    target = r * p0
    # This is inside the historical 1% window but outside the stricter
    # default fee-scaled 2 * fee window for a 5 bps pool.
    loose_but_not_strict = target + 0.01
    df = pd.DataFrame([_reverse_backrun_candidate("x2y", loose_but_not_strict)])

    strict = augment_reverse_backruns(df, fee_bps=fee_bps)
    legacy = augment_reverse_backruns(
        df,
        fee_bps=fee_bps,
        near_target_rel_tol=REVERSE_BACKRUN_LEGACY_NEAR_TARGET_REL_TOL,
    )

    assert strict.loc[0, "target_tolerance_bps"] == pytest.approx(10.0)
    assert bool(strict.loc[0, "near_target"]) is False
    assert legacy.loc[0, "target_tolerance_bps"] == pytest.approx(100.0)
    assert bool(legacy.loc[0, "near_target"]) is True


def test_augment_reverse_backruns_requires_near_target_and_positive_profit_for_candidate():
    fee_bps = 5.0
    p0 = 2.0
    r = 1.0 - fee_bps / 10_000.0
    target = r * p0
    rows = []
    profitable_near = _reverse_backrun_candidate("x2y", target)
    profitable_near.update(back_a0=-30.0, back_a1=58.0)
    rows.append(profitable_near)

    profitable_off_target = _reverse_backrun_candidate("x2y", target + 0.01)
    profitable_off_target.update(back_a0=-30.0, back_a1=58.0)
    rows.append(profitable_off_target)

    unprofitable_near = _reverse_backrun_candidate("x2y", target)
    unprofitable_near.update(back_a0=-28.0, back_a1=58.0)
    rows.append(unprofitable_near)

    same_direction_profitable = _reverse_backrun_candidate("x2y", target)
    same_direction_profitable.update(back_a0=1.0, back_a1=-100.0)
    rows.append(same_direction_profitable)

    augmented = augment_reverse_backruns(pd.DataFrame(rows), fee_bps=fee_bps)

    assert augmented["reverse_label"].tolist() == [
        "candidate",
        "off_target",
        "unprofitable",
        "wrong_back_direction",
    ]
    assert augmented["high_confidence_candidate"].tolist() == [True, False, False, False]
    assert augmented["high_confidence_candidate"].tolist() == augmented["reverse_label"].eq("candidate").tolist()
    assert augmented["reverse_subtype"].tolist() == [
        "atomic_high_confidence",
        "atomic_noisy",
        "atomic_noisy",
        "incidental",
    ]


def test_augment_reverse_backruns_adds_target_error_improvement_and_size_ratio_both_directions():
    fee_bps = 5.0
    p0 = 2.0
    r = 1.0 - fee_bps / 10_000.0
    sigma = 30.0 / 1_000.0
    target_x2y = r * p0
    target_y2x = p0 / r
    df = pd.DataFrame(
        [
            {
                **_reverse_backrun_candidate("x2y", target_x2y),
                "back_a0": -30.0,
                "back_a1": 58.0,
            },
            {
                **_reverse_backrun_candidate("y2x", target_y2x),
                "S_net_token0": -60.0,
                "S_net_token1": 60.0,
                "back_a0": 29.0,
                "back_a1": -60.0,
            },
        ]
    )

    augmented = augment_reverse_backruns(df, fee_bps=fee_bps)

    opt_x2y = 2_000.0 / r * (math.sqrt(r) - 1.0 / (1.0 + r * sigma))
    opt_y2x = 1_000.0 / r * (math.sqrt(r) - 1.0 / (1.0 + r * sigma))
    assert augmented["target_error_bps"].tolist() == pytest.approx([0.0, 0.0])
    assert augmented["target_improvement_ratio"].tolist() == pytest.approx([0.0, 0.0])
    assert augmented.loc[0, "backrun_input_obs"] == pytest.approx(58.0)
    assert augmented.loc[0, "backrun_input_opt"] == pytest.approx(opt_x2y)
    assert augmented.loc[0, "observed_vs_optimal_size_ratio"] == pytest.approx(58.0 / opt_x2y)
    assert augmented.loc[1, "backrun_input_obs"] == pytest.approx(29.0)
    assert augmented.loc[1, "backrun_input_opt"] == pytest.approx(opt_y2x)
    assert augmented.loc[1, "observed_vs_optimal_size_ratio"] == pytest.approx(29.0 / opt_y2x)


def test_detect_reverse_backrun_in_block_finds_opposite_adjacent_swaps():
    df = pd.DataFrame(
        [
            _base_row(transactionHash="0xv", origin="0xvictim", amount0=100.0, amount1=-90.0),
            _base_row(logIndex=1, transactionHash="0xa", origin="0xarb", amount0=-95.0, amount1=100.0),
        ]
    )

    rows = detect_reverse_backrun_in_block(df, _schema(df))

    assert len(rows) == 1
    assert rows[0]["pattern_type"] == "ReverseBackrun"
    assert rows[0]["arb_origin"] == "0xarb"


def test_detect_jit_in_block_finds_strict_mint_swap_burn_cycle():
    df = pd.DataFrame(
        [
            _base_row(
                eventType="Mint",
                transactionHash="0xmint",
                origin="0xattacker",
                amount0=10.0,
                amount1=10.0,
                liquidityDelta=100.0,
                tickLower=-10,
                tickUpper=10,
            ),
            _base_row(logIndex=1, transactionHash="0xvictim", origin="0xvictim", amount0=100.0, amount1=-90.0),
            _base_row(
                eventType="Burn",
                logIndex=2,
                transactionHash="0xburn",
                origin="0xattacker",
                amount0=11.0,
                amount1=9.0,
                liquidityDelta=-100.0,
                tickLower=-10,
                tickUpper=10,
            ),
        ]
    )

    rows = detect_jit_in_block(df, _schema(df))

    assert len(rows) == 1
    assert rows[0]["pattern_type"] == "Pure JIT"
    assert rows[0]["origin"] == "0xattacker"
    assert rows[0]["victim_txs"] == ["0xvictim"]
    assert rows[0]["victim_input0_gross"] == pytest.approx(100.0)
    assert rows[0]["victim_input1_gross"] == pytest.approx(0.0)
    assert rows[0]["victim_direction_count"] == 1


def test_detect_jit_in_block_rejects_victim_swap_without_directional_amounts():
    df = pd.DataFrame(
        [
            _base_row(
                eventType="Mint",
                transactionHash="0xmint",
                origin="0xattacker",
                amount0=10.0,
                amount1=10.0,
                liquidityDelta=100.0,
                tickLower=-10,
                tickUpper=10,
            ),
            _base_row(logIndex=1, transactionHash="0xvictim", origin="0xvictim", amount0=0.0, amount1=0.0),
            _base_row(
                eventType="Burn",
                logIndex=2,
                transactionHash="0xburn",
                origin="0xattacker",
                amount0=11.0,
                amount1=9.0,
                liquidityDelta=-100.0,
                tickLower=-10,
                tickUpper=10,
            ),
        ]
    )

    rows = detect_jit_in_block(df, _schema(df))

    assert rows == []


def test_augment_jit_values_mixed_direction_victim_fees_without_netting_inputs():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "S_net_token0": 0.0,
                "S_net_token1": 0.0,
                "victim_input0_gross": 100_000_000.0,
                "victim_input1_gross": 1_000_000_000_000_000_000.0,
                "victim_direction_count": 2,
                "attacker_liq_share": 0.5,
                "mint_amount0": 0.0,
                "mint_amount1": 0.0,
                "burn_amount0": 0.0,
                "burn_amount1": 0.0,
            }
        ]
    )

    augmented = augment_jit(df, fee_bps=5.0)

    assert augmented.loc[0, "victim_dir"] == "mixed"
    # 100 USDC input plus 1 WETH input at 2000 USDC/WETH, 5 bps fee, 50% LP share.
    assert augmented.loc[0, "profit_fee_usdc"] == pytest.approx(0.525)
    assert augmented.loc[0, "profit_total_usdc"] == pytest.approx(0.525)
    assert pd.isna(augmented.loc[0, "sigma_gross"])


def test_augment_jit_keeps_x2y_token0_fee_finite_without_token1_price():
    df = pd.DataFrame(
        [
            {
                "x0": 1_000_000_000.0,
                "y0": float("nan"),
                "S_net_token0": 100_000_000.0,
                "S_net_token1": -50_000_000_000_000_000.0,
                "victim_input0_gross": 100_000_000.0,
                "victim_input1_gross": 0.0,
                "victim_direction_count": 1,
                "attacker_liq_share": 0.5,
                "mint_amount0": 0.0,
                "mint_amount1": 0.0,
                "burn_amount0": 0.0,
                "burn_amount1": 0.0,
            }
        ]
    )

    augmented = augment_jit(df, fee_bps=5.0)

    assert augmented.loc[0, "victim_dir"] == "x2y"
    assert augmented.loc[0, "profit_fee_token0"] == pytest.approx(25_000.0)
    assert augmented.loc[0, "profit_fee_usdc"] == pytest.approx(0.025)
    assert augmented.loc[0, "profit_total_usdc"] == pytest.approx(0.025)


def test_detect_sandwich_in_block_finds_classical_pattern():
    df = pd.DataFrame(
        [
            _base_row(transactionHash="0xfront", origin="0xattacker", amount0=10.0, amount1=-9.0),
            _base_row(logIndex=1, transactionHash="0xvictim", origin="0xvictim", amount0=100.0, amount1=-90.0),
            _base_row(logIndex=2, transactionHash="0xback", origin="0xattacker", amount0=-95.0, amount1=100.0),
        ]
    )

    rows = detect_sandwich_in_block(df, _schema(df), min_victims=1)

    assert len(rows) == 1
    assert rows[0]["pattern_type"] == "Classical"
    assert rows[0]["front_tx"] == "0xfront"
    assert rows[0]["back_tx"] == "0xback"


def test_detect_sandwich_in_block_rejects_jit_sandwich_burn_for_different_range():
    df = pd.DataFrame(
        [
            _base_row(transactionHash="0xfront", origin="0xattacker", amount0=10.0, amount1=-9.0),
            _base_row(
                eventType="Mint",
                logIndex=1,
                transactionHash="0xmint",
                origin="0xattacker",
                amount0=10.0,
                amount1=10.0,
                liquidityDelta=100.0,
                tickLower=-10,
                tickUpper=10,
            ),
            _base_row(logIndex=2, transactionHash="0xvictim", origin="0xvictim", amount0=100.0, amount1=-90.0),
            _base_row(
                eventType="Burn",
                logIndex=3,
                transactionHash="0xburn-other-range",
                origin="0xattacker",
                amount0=11.0,
                amount1=9.0,
                liquidityDelta=-100.0,
                tickLower=10,
                tickUpper=20,
            ),
            _base_row(logIndex=4, transactionHash="0xback", origin="0xattacker", amount0=-95.0, amount1=100.0),
        ]
    )

    rows = detect_sandwich_in_block(df, _schema(df), min_victims=1)

    assert rows == []


def test_detect_sandwich_in_block_rejects_front_swap_without_directional_amounts():
    df = pd.DataFrame(
        [
            _base_row(transactionHash="0xfront", origin="0xattacker", amount0=0.0, amount1=0.0),
            _base_row(logIndex=1, transactionHash="0xvictim", origin="0xvictim", amount0=-100.0, amount1=90.0),
            _base_row(logIndex=2, transactionHash="0xback", origin="0xattacker", amount0=95.0, amount1=-100.0),
        ]
    )

    rows = detect_sandwich_in_block(df, _schema(df), min_victims=1)

    assert rows == []


def test_augment_jit_adds_realized_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "S_net_token0": 100_000_000.0,
                "S_net_token1": -50_000_000_000_000_000.0,
                "attacker_liq_share": 0.5,
                "mint_amount0": 1_000_000.0,
                "mint_amount1": 1_000_000_000_000_000_000.0,
                "burn_amount0": 3_000_000.0,
                "burn_amount1": 1_100_000_000_000_000_000.0,
            }
        ]
    )

    augmented = augment_jit(df, fee_bps=5.0)

    assert augmented.loc[0, "usdc_per_weth_q96"] == pytest.approx(2_000.0)
    assert augmented.loc[0, "profit_fee_usdc"] == pytest.approx(0.025)
    assert augmented.loc[0, "lp_inventory_change_usdc"] == pytest.approx(202.0)
    assert augmented.loc[0, "profit_total_usdc"] == pytest.approx(202.025)


def test_augment_jit_adds_y2x_fee_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "S_net_token0": -2_000_000_000.0,
                "S_net_token1": 1_000_000_000_000_000_000.0,
                "attacker_liq_share": 0.5,
                "mint_amount0": 0.0,
                "mint_amount1": 0.0,
                "burn_amount0": 0.0,
                "burn_amount1": 0.0,
            }
        ]
    )

    augmented = augment_jit(df, fee_bps=5.0)

    assert augmented.loc[0, "victim_dir"] == "y2x"
    assert augmented.loc[0, "profit_fee_usdc"] == pytest.approx(0.5)
    assert augmented.loc[0, "profit_total_usdc"] == pytest.approx(0.5)


def test_augment_sandwich_adds_realized_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "pattern_type": "Classical",
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "front_dir": "swap_x2y",
                "front_a0": 10_000_000.0,
                "front_a1": -5_000_000_000_000_000.0,
                "back_a0": -12_000_000.0,
                "back_a1": 5_000_000_000_000_000.0,
                "S_net_token0": 100_000_000.0,
                "S_net_token1": -50_000_000_000_000_000.0,
                "P_victim_pre": y0 / x0,
                "P_victim_post": (y0 / x0) * 0.99,
            }
        ]
    )

    augmented = augment_sandwich(df, fee_bps=5.0, gamma=0.01, grid_n=8)

    assert augmented.loc[0, "usdc_per_weth_q96"] == pytest.approx(2_000.0)
    assert augmented.loc[0, "profit_usdc_base"] == pytest.approx(2.0)
    assert augmented.loc[0, "profit_usdc"] == pytest.approx(2.0)


def test_augment_sandwich_adds_y2x_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "pattern_type": "Classical",
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "front_dir": "swap_y2x",
                "front_a0": -10_000_000.0,
                "front_a1": 5_000_000_000_000_000.0,
                "back_a0": 10_000_000.0,
                "back_a1": -6_000_000_000_000_000.0,
                "S_net_token0": -100_000_000.0,
                "S_net_token1": 50_000_000_000_000_000.0,
                "P_victim_pre": y0 / x0,
                "P_victim_post": (y0 / x0) * 1.01,
            }
        ]
    )

    augmented = augment_sandwich(df, fee_bps=5.0, gamma=0.01, grid_n=8)

    assert augmented.loc[0, "victim_dir"] == "y2x"
    assert augmented.loc[0, "profit_usdc_base"] == pytest.approx(2.0)
    assert augmented.loc[0, "profit_usdc"] == pytest.approx(2.0)


def test_augment_reverse_backruns_adds_observed_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "victim_dir": "x2y",
                "S_net_token0": 100_000_000.0,
                "S_net_token1": -50_000_000_000_000_000.0,
                "back_a0": -10_000_000.0,
                "back_a1": 4_000_000_000_000_000.0,
                "P_victim_pre": y0 / x0,
                "P_victim_post": (y0 / x0) * 0.99,
                "P_back_post": (y0 / x0) * 0.995,
            }
        ]
    )

    augmented = augment_reverse_backruns(df, fee_bps=5.0)

    assert augmented.loc[0, "usdc_per_weth_q96"] == pytest.approx(2_000.0)
    assert augmented.loc[0, "profit_obs_usdc"] == pytest.approx(2.0)


def test_augment_reverse_backruns_adds_y2x_observed_profit_usdc_from_sqrt_price_q96():
    x0, y0, sqrt_q96 = _reserves_for_usdc_weth_price(usdc_per_weth=2_000.0)
    df = pd.DataFrame(
        [
            {
                "x0": x0,
                "y0": y0,
                "sqrtP0_Q96": sqrt_q96,
                "victim_dir": "y2x",
                "S_net_token0": -100_000_000.0,
                "S_net_token1": 50_000_000_000_000_000.0,
                "back_a0": 8_000_000.0,
                "back_a1": -5_000_000_000_000_000.0,
                "P_victim_pre": y0 / x0,
                "P_victim_post": (y0 / x0) * 1.01,
                "P_back_post": (y0 / x0) * 1.005,
            }
        ]
    )

    augmented = augment_reverse_backruns(df, fee_bps=5.0)

    assert augmented.loc[0, "profit_obs_usdc"] == pytest.approx(2.0)
