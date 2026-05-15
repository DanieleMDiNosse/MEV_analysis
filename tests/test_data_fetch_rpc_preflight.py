from __future__ import annotations

from typing import Any

import pytest

import data_fetch


class FakeRPCResponse:
    """Minimal response object for mocked JSON-RPC HTTP calls."""

    def __init__(self, payload: dict[str, Any], *, status_code: int = 200, text: str = "") -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self) -> dict[str, Any]:
        return self._payload


def test_preflight_rpc_urls_filters_bad_endpoints(monkeypatch, capsys):
    calls: list[tuple[str, str, list[Any]]] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float):
        method = str(json["method"])
        params = list(json["params"])
        calls.append((url, method, params))

        if "wrong-chain" in url:
            return FakeRPCResponse({"result": "0x5"})
        if "broken-logs" in url:
            if method == "eth_getLogs":
                return FakeRPCResponse(
                    {"error": {"code": -32603, "message": "Internal error"}}
                )
            return FakeRPCResponse({"result": "0x1"})
        if method == "eth_getLogs":
            return FakeRPCResponse({"result": []})
        return FakeRPCResponse({"result": "0x1"})

    monkeypatch.setattr(data_fetch.requests, "post", fake_post)

    filtered = data_fetch.preflight_rpc_urls(
        "https://good.example/key https://wrong-chain.example https://broken-logs.example",
        pool="0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
        probe_block=16_308_193,
        timeout_seconds=0.1,
    )

    assert filtered == "https://good.example/key"

    output = capsys.readouterr().out
    assert "== RPC preflight ==" in output
    assert "[KEEP] good.example" in output
    assert "[DROP] wrong-chain.example  wrong chain_id=5" in output
    assert "[DROP] broken-logs.example  eth_getLogs failed" in output
    assert "kept 1/3 endpoint(s)" in output

    good_log_calls = [
        params[0]
        for url, method, params in calls
        if url == "https://good.example/key" and method == "eth_getLogs"
    ]
    assert good_log_calls == [
        {
            "address": "0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
            "fromBlock": hex(16_308_193),
            "toBlock": hex(16_308_193),
            "topics": [data_fetch.SWAP_TOPIC0],
        }
    ]


def test_preflight_rpc_urls_raises_when_all_endpoints_are_dropped(monkeypatch):
    def fake_post(url: str, *, json: dict[str, Any], timeout: float):
        return FakeRPCResponse({"error": {"code": -32700, "message": "bad gateway"}})

    monkeypatch.setattr(data_fetch.requests, "post", fake_post)

    with pytest.raises(RuntimeError, match="No usable Ethereum mainnet RPC endpoints"):
        data_fetch.preflight_rpc_urls(
            "https://bad-a.example https://bad-b.example",
            pool="0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
            probe_block=16_308_193,
            timeout_seconds=0.1,
        )
