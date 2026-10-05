from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import requests

from quarantined_rpc import QuarantinedRPCError
from quarantined_rpc import QuarantinedRPC
from univ3_rpc_swap_liquidity import SWAP_TOPIC0
from univ3_rpc_swap_liquidity import fetch_swap_liquidity_map
from univ3_rpc_swap_liquidity import fetch_swap_liquidity_from_receipts


POOL = "0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640"


class FakeRPCResponse:
    """Minimal response object for mocked JSON-RPC HTTP calls."""

    def __init__(
        self,
        payload: Any,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        json_exc: Exception | None = None,
    ) -> None:
        self._payload = payload
        self._json_exc = json_exc
        self.status_code = status_code
        self.headers: dict[str, str] = dict(headers or {})
        self.text = ""

    def json(self) -> Any:
        if self._json_exc is not None:
            raise self._json_exc
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _word(value: int) -> str:
    return int(value).to_bytes(32, byteorder="big", signed=False).hex()


def _swap_log(block_number: int, log_index: int = 0) -> dict[str, Any]:
    # Swap event data encodes amount0, amount1, sqrtPriceX96, liquidity, tick.
    data = "0x" + _word(0) + _word(0) + _word(0) + _word(block_number * 10) + _word(0)
    return {
        "blockNumber": hex(int(block_number)),
        "logIndex": hex(int(log_index)),
        "data": data,
    }


def _block_span(params: list[Any]) -> tuple[int, int]:
    filt = params[0]
    start = int(str(filt["fromBlock"]), 16)
    end = int(str(filt["toBlock"]), 16)
    return start, end


def test_log_workload_growth_and_failure_are_endpoint_local() -> None:
    rpc = QuarantinedRPC(
        ["https://a.example", "https://b.example"],
        initial_log_chunk_blocks=8,
        max_log_chunk_blocks=20,
        log_growth_successes=2,
    )

    rpc.note_log_failure(0, "range too large")
    rpc.note_log_success(1, result_count=1, soft_log_limit=100)
    rpc.note_log_success(1, result_count=1, soft_log_limit=100)

    rows = {row["endpoint"]: row for row in rpc.adaptive_log_snapshot()}
    assert rows["a.example"]["chunk_blocks"] == 4
    assert rows["a.example"]["failures"] == 1
    assert rows["b.example"]["chunk_blocks"] == 12
    assert rows["b.example"]["successes"] == 2


def test_fetch_swap_liquidity_uses_endpoint_specific_adaptive_spans() -> None:
    calls: list[tuple[str, int, int]] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        start, end = _block_span(list(json["params"]))
        calls.append((url, start, end))
        span = end - start + 1
        if "small" in url and span > 2:
            return FakeRPCResponse(
                {"error": {"code": -32602, "message": "range is too large"}}
            )
        return FakeRPCResponse({"result": [_swap_log(block) for block in range(start, end + 1)]})

    rpc = QuarantinedRPC(
        ["https://small.example", "https://large.example"],
        initial_log_chunk_blocks=4,
        max_log_chunk_blocks=8,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        8,
        chunk_blocks=4,
        max_chunk_blocks=8,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
    )

    assert sorted(block for block, _ in out) == list(range(1, 9))
    assert out[(5, 0)] == 50
    assert calls[0] == ("https://small.example", 1, 4)
    assert ("https://small.example", 5, 6) in calls

    rows = {row["endpoint"]: row for row in rpc.adaptive_log_snapshot()}
    assert rows["small.example"]["chunk_blocks"] == 2
    assert rows["small.example"]["failures"] == 1
    assert rows["large.example"]["chunk_blocks"] == 4
    assert rows["large.example"]["successes"] >= 1


def test_fetch_swap_liquidity_retries_when_soft_log_limit_is_exceeded() -> None:
    calls: list[tuple[int, int]] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        start, end = _block_span(list(json["params"]))
        calls.append((start, end))
        span = end - start + 1
        if span > 2:
            return FakeRPCResponse(
                {"result": [_swap_log(start), _swap_log(start + 1), _swap_log(start + 2)]}
            )
        return FakeRPCResponse({"result": [_swap_log(block) for block in range(start, end + 1)]})

    rpc = QuarantinedRPC(
        ["https://logs.example"],
        initial_log_chunk_blocks=4,
        max_log_chunk_blocks=8,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        4,
        chunk_blocks=4,
        max_chunk_blocks=8,
        soft_log_limit=2,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
    )

    assert calls == [(1, 4), (1, 2), (3, 4)]
    assert sorted(block for block, _ in out) == [1, 2, 3, 4]

    rows = rpc.adaptive_log_snapshot()
    assert rows[0]["chunk_blocks"] == 2
    assert rows[0]["failures"] == 1


def test_fetch_swap_liquidity_retries_incomplete_expected_logs() -> None:
    calls: list[tuple[str, int, int]] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        start, end = _block_span(list(json["params"]))
        calls.append((url, start, end))
        if "empty" in url:
            return FakeRPCResponse({"result": []})
        return FakeRPCResponse({"result": [_swap_log(block) for block in range(start, end + 1)]})

    rpc = QuarantinedRPC(
        ["https://empty.example", "https://complete.example"],
        initial_log_chunk_blocks=2,
        max_log_chunk_blocks=4,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        2,
        chunk_blocks=2,
        max_chunk_blocks=4,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
        required_keys={(1, 0), (2, 0)},
    )

    assert calls[0] == ("https://empty.example", 1, 2)
    assert calls[1] == ("https://complete.example", 1, 2)
    assert sorted(out) == [(1, 0), (2, 0)]

    rows = {row["endpoint"]: row for row in rpc.adaptive_log_snapshot()}
    assert rows["empty.example"]["failures"] == 1
    assert "incomplete eth_getLogs response" in str(rows["empty.example"]["last_error"])


def test_fetch_swap_liquidity_merges_partial_expected_logs_across_retries() -> None:
    calls: list[str] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        calls.append(url)
        if "first" in url:
            return FakeRPCResponse({"result": [_swap_log(1, 0)]})
        return FakeRPCResponse({"result": [_swap_log(1, 1)]})

    rpc = QuarantinedRPC(
        ["https://first.example", "https://second.example"],
        initial_log_chunk_blocks=1,
        max_log_chunk_blocks=1,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        1,
        chunk_blocks=1,
        max_chunk_blocks=1,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
        required_keys={(1, 0), (1, 1)},
    )

    assert calls == ["https://first.example", "https://second.example"]
    assert sorted(out) == [(1, 0), (1, 1)]


def test_fetch_swap_liquidity_can_return_partial_map_after_exhausted_incomplete_logs() -> None:
    calls = 0

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        nonlocal calls
        calls += 1
        return FakeRPCResponse({"result": []})

    rpc = QuarantinedRPC(
        ["https://incomplete.example"],
        initial_log_chunk_blocks=1,
        max_log_chunk_blocks=1,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        1,
        chunk_blocks=1,
        max_chunk_blocks=1,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
        required_keys={(1, 0)},
        allow_incomplete_required=True,
    )

    assert out == {}
    assert calls == 6


def test_fetch_swap_liquidity_raises_after_exhausted_incomplete_logs_by_default() -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse({"result": []})

    rpc = QuarantinedRPC(
        ["https://incomplete.example"],
        initial_log_chunk_blocks=1,
        max_log_chunk_blocks=1,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    with pytest.raises(QuarantinedRPCError, match="Incomplete eth_getLogs responses"):
        fetch_swap_liquidity_map(
            object(),
            POOL,
            1,
            1,
            chunk_blocks=1,
            max_chunk_blocks=1,
            soft_log_limit=100,
            politeness_sleep_range=(0.0, 0.0),
            rpc=rpc,
            required_keys={(1, 0)},
        )


def test_fetch_swap_liquidity_can_return_partial_map_after_exhausted_rpc_errors() -> None:
    calls = 0

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        nonlocal calls
        calls += 1
        return FakeRPCResponse({"error": {"code": -32603, "message": "provider exploded"}})

    rpc = QuarantinedRPC(
        ["https://failing.example"],
        initial_log_chunk_blocks=1,
        max_log_chunk_blocks=1,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        1,
        chunk_blocks=1,
        max_chunk_blocks=1,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
        required_keys={(1, 0)},
        allow_incomplete_required=True,
    )

    assert out == {}
    assert calls == 6


def test_fetch_swap_liquidity_from_receipts_decodes_exact_missing_swap() -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        assert json["method"] == "eth_getTransactionReceipt"
        return FakeRPCResponse(
            {
                "result": {
                    "blockNumber": "0x1",
                    "logs": [
                        {
                            "address": POOL.lower(),
                            "topics": [SWAP_TOPIC0],
                            "blockNumber": "0x1",
                            "logIndex": "0x7",
                            "data": _swap_log(123, 7)["data"],
                        }
                    ],
                }
            }
        )

    rpc = QuarantinedRPC(["https://receipt.example"])
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_from_receipts(
        object(),
        POOL,
        [(1, 7, "0xabc")],
        rpc=rpc,
        politeness_sleep_range=(0.0, 0.0),
    )

    assert out == {(1, 7): 1230}


def test_call_endpoint_once_wraps_malformed_json_as_quarantined_error() -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse(
            {},
            json_exc=requests.exceptions.JSONDecodeError("unterminated", "{}", 1),
        )

    rpc = QuarantinedRPC(["https://bad-json.example"])
    rpc._session = SimpleNamespace(post=fake_post)

    with pytest.raises(QuarantinedRPCError, match="Malformed or non-JSON response"):
        rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    rows = rpc.adaptive_log_snapshot()
    assert rows[0]["quarantine_seconds"] > 0


def test_call_endpoint_once_rejects_parsed_non_object_json() -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse([])

    rpc = QuarantinedRPC(["https://bad-json-shape.example"])
    rpc._session = SimpleNamespace(post=fake_post)

    with pytest.raises(QuarantinedRPCError, match="expected object"):
        rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    rows = rpc.adaptive_log_snapshot()
    assert rows[0]["quarantine_seconds"] > 0


def test_rpc_errors_do_not_expose_full_endpoint_urls() -> None:
    import traceback

    secret_url = "https://api-key:super-secret-password@rpc.example:443/v3/super-secret-token"

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse(
            {
                "error": {
                    "code": -32603,
                    "message": f"provider exploded for {url}?token=hidden password=do-not-print",
                }
            }
        )

    rpc = QuarantinedRPC([secret_url], max_attempts=1, backoff_base_seconds=0.0)
    rpc._session = SimpleNamespace(post=fake_post)

    assert rpc.endpoint_short_name(0) == "rpc.example:443"

    with pytest.raises(QuarantinedRPCError) as endpoint_exc:
        rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])
    with pytest.raises(QuarantinedRPCError) as call_exc:
        rpc.call("eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    def fake_connection_error(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        raise requests.ConnectionError(f"connection failed for {url}")

    leaking_rpc = QuarantinedRPC([secret_url], max_attempts=1, backoff_base_seconds=0.0)
    leaking_rpc._session = SimpleNamespace(post=fake_connection_error)
    with pytest.raises(QuarantinedRPCError) as connection_exc:
        leaking_rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    def fake_transient_provider_error(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse(
            {
                "error": {
                    "code": -32603,
                    "message": f"upstream connection failed for {url}?token=hidden",
                }
            }
        )

    transient_rpc = QuarantinedRPC([secret_url], max_attempts=1, backoff_base_seconds=0.0)
    transient_rpc._session = SimpleNamespace(post=fake_transient_provider_error)
    with pytest.raises(QuarantinedRPCError) as transient_exc:
        transient_rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    messages = [
        str(endpoint_exc.value),
        str(call_exc.value),
        str(connection_exc.value),
        str(transient_exc.value),
        str(transient_rpc._endpoints[0].last_error),
    ]
    messages.append("".join(traceback.format_exception(connection_exc.type, connection_exc.value, connection_exc.tb)))
    for message in messages:
        assert "rpc.example:443" in message
        assert secret_url not in message
        assert "api-key" not in message
        assert "super-secret-password" not in message
        assert "super-secret-token" not in message
        assert "hidden" not in message
        assert "do-not-print" not in message


def test_call_retries_after_malformed_json_response() -> None:
    calls: list[str] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        calls.append(url)
        if "bad-json" in url:
            return FakeRPCResponse(
                {},
                json_exc=requests.exceptions.JSONDecodeError("unterminated", "{}", 1),
            )
        return FakeRPCResponse({"result": []})

    rpc = QuarantinedRPC(
        ["https://bad-json.example", "https://good.example"],
        max_attempts=2,
        backoff_base_seconds=0.0,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = rpc.call("eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])

    assert out == []
    assert calls == ["https://bad-json.example", "https://good.example"]


def test_fetch_swap_liquidity_retries_after_malformed_json_response() -> None:
    calls: list[str] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        calls.append(url)
        if "bad-json" in url:
            return FakeRPCResponse(
                {},
                json_exc=requests.exceptions.JSONDecodeError("unterminated", "{}", 1),
            )
        return FakeRPCResponse({"result": [_swap_log(1, 0)]})

    rpc = QuarantinedRPC(
        ["https://bad-json.example", "https://good.example"],
        initial_log_chunk_blocks=1,
        max_log_chunk_blocks=1,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    out = fetch_swap_liquidity_map(
        object(),
        POOL,
        1,
        1,
        chunk_blocks=1,
        max_chunk_blocks=1,
        soft_log_limit=100,
        politeness_sleep_range=(0.0, 0.0),
        rpc=rpc,
        required_keys={(1, 0)},
    )

    assert calls == ["https://bad-json.example", "https://good.example"]
    assert out == {(1, 0): 10}


def test_repeated_rate_limits_extend_endpoint_cooldown() -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeRPCResponse:
        return FakeRPCResponse({"error": None}, status_code=429)

    rpc = QuarantinedRPC(
        ["https://limited.example"],
        rate_limit_base_quarantine_seconds=60.0,
        rate_limit_max_quarantine_seconds=300.0,
    )
    rpc._session = SimpleNamespace(post=fake_post)

    with pytest.raises(QuarantinedRPCError):
        rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])
    first_until = rpc._endpoints[0].quarantine_until

    # Force the endpoint selectable again so this unit test can exercise the
    # second consecutive 429 without sleeping for real time.
    rpc._endpoints[0].quarantine_until = 0.0
    with pytest.raises(QuarantinedRPCError):
        rpc.call_endpoint_once(0, "eth_getLogs", [{"fromBlock": "0x1", "toBlock": "0x1"}])
    second_until = rpc._endpoints[0].quarantine_until

    assert rpc._endpoints[0].rate_limit_streak == 2
    assert rpc._endpoints[0].rate_limit_count == 2
    assert second_until - first_until >= 50.0
