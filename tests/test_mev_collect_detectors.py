from __future__ import annotations

import pandas as pd

from mev_collect import (
    Q96,
    Schema,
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
