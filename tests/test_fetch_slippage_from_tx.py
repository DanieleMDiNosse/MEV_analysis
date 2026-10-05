from __future__ import annotations

import pandas as pd
import pytest

import fetch_slippage_from_tx as slippage


def test_unique_tx_hashes_accepts_canonical_swap_rows():
    df = pd.DataFrame(
        [
            {
                "eventType": "Swap",
                "transactionHash": "0xAAA",
                "amount0": "100.0",
                "amount1": "-95.0",
            },
            {
                "eventType": "Swap",
                "transactionHash": "0xBBB",
                "amount0": "-1.5",
                "amount1": "1.0",
            },
            {
                "eventType": "Mint",
                "transactionHash": "0xMINT",
                "amount0": "10",
                "amount1": "10",
            },
            {
                "eventType": "swap_x2y",
                "transactionHash": "0xCCC",
                "amount0": None,
                "amount1": None,
            },
            {
                "eventType": "Swap",
                "transactionHash": "0xAAA",
                "amount0": "200.0",
                "amount1": "-190.0",
            },
        ]
    )

    hashes = slippage._unique_tx_hashes(df)

    assert hashes == ["0xaaa", "0xbbb", "0xccc"]


def test_unique_tx_hashes_warns_for_ambiguous_canonical_swap_rows():
    df = pd.DataFrame(
        [
            {
                "eventType": "Swap",
                "transactionHash": "0xAMBIGUOUS",
                "amount0": "10",
                "amount1": "5",
            },
            {
                "eventType": "swap_y2x",
                "transactionHash": "0xLEGACY",
                "amount0": None,
                "amount1": None,
            },
        ]
    )

    with pytest.warns(RuntimeWarning, match="Skipped 1 canonical"):
        hashes = slippage._unique_tx_hashes(df)

    assert hashes == ["0xlegacy"]


def test_unique_tx_hashes_raises_when_no_eligible_swaps_found():
    df = pd.DataFrame(
        [
            {
                "eventType": "Swap",
                "transactionHash": "0xAMBIGUOUS",
                "amount0": "0",
                "amount1": "-5",
            },
            {
                "eventType": "Burn",
                "transactionHash": "0xBURN",
                "amount0": "1",
                "amount1": "1",
            },
        ]
    )

    with pytest.warns(RuntimeWarning, match="Skipped 1 canonical"):
        with pytest.raises(ValueError, match="No eligible swap transaction hashes"):
            slippage._unique_tx_hashes(df)


def test_public_rpc_defaults_cover_data_fetch_fallback_set():
    expected = {
        "https://eth.llamarpc.com",
        "https://cloudflare-eth.com",
        "https://ethereum.publicnode.com",
        "https://eth.drpc.org",
        "https://1rpc.io/eth",
        "https://rpc.ankr.com/eth",
        "https://rpc.flashbots.net/fast",
    }

    assert expected.issubset(set(slippage.DEFAULT_RPC_URLS))


def test_get_w3_uses_shared_multi_endpoint_default_fallback(monkeypatch):
    monkeypatch.delenv("WEB3_PROVIDER_URI", raising=False)
    monkeypatch.delenv("MEV_RPC_URLS", raising=False)
    sentinel = object()
    observed: dict[str, object] = {}

    def fake_create_mainnet_web3(*, default_urls, request_timeout):
        observed["default_urls"] = tuple(default_urls)
        observed["request_timeout"] = request_timeout
        return sentinel

    monkeypatch.setattr(slippage, "DEFAULT_RPC_URLS", ("https://a.example", "https://b.example"), raising=False)
    monkeypatch.setattr(slippage, "create_mainnet_web3", fake_create_mainnet_web3, raising=False)

    assert slippage.get_w3() is sentinel
    assert observed == {
        "default_urls": ("https://a.example", "https://b.example"),
        "request_timeout": 60.0,
    }


def test_compute_slippage_from_dataframe_passes_canonical_hashes(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "eventType": "Swap",
                "transactionHash": "0xAAA",
                "amount0": "100",
                "amount1": "-90",
            },
            {
                "eventType": "Collect",
                "transactionHash": "0xIGNORE",
                "amount0": "1",
                "amount1": "1",
            },
        ]
    )
    observed_hashes: list[str] = []

    def fake_compute_slippage_for_hashes(hashes):
        observed_hashes.extend(list(hashes))
        return pd.DataFrame({"transactionHash": observed_hashes})

    monkeypatch.setattr(
        slippage,
        "compute_slippage_for_hashes",
        fake_compute_slippage_for_hashes,
    )

    out = slippage.compute_slippage_from_dataframe(df)

    assert observed_hashes == ["0xaaa"]
    assert out["transactionHash"].tolist() == ["0xaaa"]
