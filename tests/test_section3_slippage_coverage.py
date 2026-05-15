from __future__ import annotations

from pathlib import Path

import pandas as pd

import section3_slippage_coverage as coverage


def test_run_decoder_uses_shared_rpc_fallback_without_web3_provider_uri(monkeypatch, tmp_path):
    monkeypatch.delenv("WEB3_PROVIDER_URI", raising=False)
    monkeypatch.delenv("MEV_RPC_URLS", raising=False)
    calls: list[list[str]] = []

    def fake_run(cmd, *, check):
        calls.append([str(part) for part in cmd])

    monkeypatch.setattr(coverage.subprocess, "run", fake_run)

    decoder_input = tmp_path / "decoder_input.csv"
    slippage_csv = tmp_path / "section3_victim_slippage.csv"
    coverage.run_decoder_if_requested(decoder_input, slippage_csv, run_decoder=True)

    assert calls
    assert calls[0][-4:] == ["--csv", str(decoder_input), "--out", str(slippage_csv)]
    assert Path(calls[0][1]).name == "fetch_slippage_from_tx.py"


def test_build_victim_hash_frame_pure_jit_carries_alpha():
    jit = pd.DataFrame(
        {
            "block_number": [1],
            "pattern_type": ["Pure JIT"],
            "origin": ["0xsearcher"],
            "mint_tx": ["0xmint"],
            "burn_tx": ["0xburn"],
            "victim_txs": ["['0xvictim']"],
            "sigma_gross": [0.01],
            "r": [0.9995],
            "attacker_liq_share": [0.5],
        }
    )
    sandwich = pd.DataFrame(
        columns=[
            "block_number",
            "pattern_type",
            "origin",
            "front_tx",
            "mint_tx",
            "burn_tx",
            "back_tx",
            "victim_txs",
            "sigma_gross",
            "eps_gross",
            "attacker_liq_share",
            "r",
        ]
    )
    reverse = pd.DataFrame(
        columns=[
            "block_number",
            "pattern_type",
            "arb_origin",
            "victim_tx",
            "back_tx",
            "sigma_gross",
            "r",
            "reverse_label",
        ]
    )

    frame = coverage.build_victim_hash_frame(
        jit,
        sandwich,
        reverse,
        jit_path=Path("jit_cycles_tidy_5.csv"),
        sandwich_path=Path("sandwich_attacks_tidy_5.csv"),
        reverse_path=Path("reverse_backruns_tidy_5.csv"),
    )

    assert frame.loc[0, "alpha"] == 1.0
