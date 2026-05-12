"""
univ3_rpc_swap_liquidity.py — Fetch Swap.liquidity via eth_getLogs with retries.

The Uniswap v3 Swap event includes the pool's active liquidity after the swap.
This value is NOT reliably available in the subgraph, but it is required to
compute correct running-state columns (L_before/L_after, x/y virtual reserves).

This module fetches Swap logs for a pool over a block range and decodes
`liquidity` from the event data. It is designed to be resilient to common
public-RPC limitations (range too large, too many results, 413, 429, timeouts).
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union

from web3 import Web3

from quarantined_rpc import QuarantinedRPC, QuarantinedRPCError


SWAP_TOPIC0 = "0x" + Web3.keccak(text="Swap(address,address,int256,int256,uint160,uint128,int24)").hex()


RETRYABLE_SUBSTRINGS = (
    "timeout",
    "timed out",
    "429",
    "rate limit",
    "too many request",
    "limit exceeded",
    "503",
    "502",
    "500",
    "gateway",
    "temporarily unavailable",
    "413",
    "payload too large",
    "request entity too large",
    "entity too large",
    "content too big",
    "range is too large",
    "query returned more than",
    "exceeds max results",
    "-32005",
    "-32603",
    "-32602",
)


def _to_int(x: Union[int, str, None]) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, int):
        return x
    s = str(x)
    if s.startswith("0x"):
        return int(s, 16)
    try:
        return int(s)
    except Exception:
        return None


def _hexish(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex()
    hex_method = getattr(value, "hex", None)
    if callable(hex_method):
        try:
            h = str(hex_method())
            return h if h.startswith("0x") else "0x" + h
        except Exception:
            pass
    return str(value)


def _decode_liquidity_from_data(data: Any) -> Optional[int]:
    """
    Decode Swap.liquidity from the ABI-encoded log data.

    Parameters
    ----------
    data:
        Log `data` field (0x-hex string or bytes-like).

    Returns
    -------
    int | None
        Decoded liquidity as int, or None if data is malformed.

    Notes
    -----
    Swap event data encodes 5 words (5*32 bytes):
      amount0, amount1, sqrtPriceX96, liquidity, tick
    Liquidity is the 4th word at offset 96..128 bytes.
    """
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        b = bytes(data)
    else:
        s = str(data)
        if s.startswith("0x"):
            s = s[2:]
        try:
            b = bytes.fromhex(s)
        except Exception:
            return None
    if len(b) < 160:
        return None
    return int.from_bytes(b[96:128], byteorder="big", signed=False)


def fetch_swap_liquidity_map(
    w3: Any,
    pool: str,
    start_block: int,
    end_block: int,
    chunk_blocks: int = 500,
    max_chunk_blocks: int = 200,
    soft_log_limit: int = 9000,
    max_retries: int = 6,
    backoff_base_seconds: float = 0.8,
    politeness_sleep_range: Tuple[float, float] = (0.05, 0.15),
    rpc: Optional[QuarantinedRPC] = None,
    required_keys: Optional[Set[Tuple[int, int]]] = None,
    allow_incomplete_required: bool = False,
) -> Dict[Tuple[int, int], int]:
    """
    Fetch a mapping (blockNumber, logIndex) -> Swap.liquidity for a block range.

    Parameters
    ----------
    w3:
        A Web3 instance (ideally created via `create_multi_provider_web3` for failover).
    pool:
        Pool address (0x...) - checksum or lowercase is fine.
    start_block, end_block:
        Inclusive block range.
    chunk_blocks:
        Initial chunk size in blocks. With a `QuarantinedRPC`, this is the
        initial per-endpoint adaptive span. Without `QuarantinedRPC`, this is
        the fixed outer loop chunk size.
    max_chunk_blocks:
        Maximum per-endpoint adaptive span when `rpc` is provided.
    soft_log_limit:
        If a successful `eth_getLogs` call returns more than this number of logs,
        the range is split to avoid exceeding provider result caps.
    max_retries:
        Maximum retries for transient errors before range splitting.
    backoff_base_seconds:
        Base for exponential backoff on retryable errors.
    politeness_sleep_range:
        Sleep interval (min,max) after each successful `eth_getLogs` call to reduce
        burst 429s on public RPCs.
    rpc:
        Optional quarantine-aware JSON-RPC caller. If provided, this function uses
        `rpc.call("eth_getLogs", ...)` instead of `w3.eth.get_logs(...)` and will
        respect `Retry-After` on HTTP 429 by quarantining the offending endpoint.
    required_keys:
        Optional set of `(blockNumber, logIndex)` swap keys expected from the
        caller's event stream. When provided with `rpc`, a range is not accepted
        until all expected keys inside that range are present in the decoded logs.
    allow_incomplete_required:
        If True, return the partial decoded map after repeated incomplete
        responses instead of raising. Callers can then recover the remaining
        exact swaps via transaction receipts.

    Returns
    -------
    dict
        Mapping from (blockNumber, logIndex) to decoded `liquidity` (int).

    Notes
    -----
    - Units of work parallelism: none. This function intentionally avoids concurrent
      getLogs calls because they often trigger rate limits across endpoints.
    - Determinism: deterministic given RPC responses; ordering is irrelevant because
      the output is a dict keyed by (blockNumber, logIndex).

    Examples
    --------
    >>> # Typical usage (constructed once and reused across calls)
    >>> from quarantined_rpc import QuarantinedRPC
    >>> rpc = QuarantinedRPC([\"http://localhost:8545\"], max_attempts=1)
    >>> isinstance(rpc, QuarantinedRPC)
    True
    """
    if end_block < start_block:
        return {}

    pool_checksum = Web3.to_checksum_address(pool)
    out: Dict[Tuple[int, int], int] = {}
    required = set(required_keys or set())

    def _sleep_backoff(attempt: int) -> None:
        delay = backoff_base_seconds * (2**attempt) + random.uniform(0.0, backoff_base_seconds)
        time.sleep(delay)

    def _is_retryable(msg_lower: str) -> bool:
        return any(s in msg_lower for s in RETRYABLE_SUBSTRINGS)

    def _get_logs_range(a: int, b: int) -> Optional[Iterable[Dict[str, Any]]]:
        if rpc is not None:
            # Direct JSON-RPC call with quarantine-aware endpoint rotation.
            filt = {
                "fromBlock": hex(int(a)),
                "toBlock": hex(int(b)),
                "address": pool_checksum,
                "topics": [SWAP_TOPIC0],
            }
            logs = rpc.call("eth_getLogs", [filt])
            lo, hi = politeness_sleep_range
            if hi > 0:
                time.sleep(random.uniform(max(0.0, lo), max(0.0, hi)))
            return logs

        # Fallback: use Web3 provider (may be randomised by eth_defi's fallback provider).
        filt = {
            "fromBlock": int(a),
            "toBlock": int(b),
            "address": pool_checksum,
            "topics": [SWAP_TOPIC0],
        }
        for attempt in range(max_retries):
            try:
                logs = w3.eth.get_logs(filt)
                # small sleep to reduce burstiness across providers
                lo, hi = politeness_sleep_range
                if hi > 0:
                    time.sleep(random.uniform(max(0.0, lo), max(0.0, hi)))
                return logs
            except Exception as exc:
                msg = str(exc).lower()
                if attempt < max_retries - 1 and _is_retryable(msg):
                    _sleep_backoff(attempt)
                    continue
                raise
        return None

    def _yield_logs_adaptive(a: int, b: int, depth: int = 0) -> None:
        if a > b:
            return
        # Avoid pathological recursion; at worst go down to single blocks.
        if depth > 40 and a < b:
            mid = (a + b) // 2
            _yield_logs_adaptive(a, mid, depth + 1)
            _yield_logs_adaptive(mid + 1, b, depth + 1)
            return

        try:
            logs = _get_logs_range(a, b)
        except QuarantinedRPCError:
            # All endpoints exhausted/quarantined — splitting the range won't
            # help (it doubles requests to the same rate-limited endpoints).
            # Re-raise so the caller can decide how to handle it.
            if a == b:
                print(f"  ⚠️  RPC: giving up on block {a} (all endpoints rate-limited)", flush=True)
                return
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if a == b:
                print(f"  ⚠️  RPC: giving up on block {a} ({exc.__class__.__name__})", flush=True)
                return
            if _is_retryable(msg):
                mid = (a + b) // 2
                _yield_logs_adaptive(a, mid, depth + 1)
                _yield_logs_adaptive(mid + 1, b, depth + 1)
                return
            # non-retryable errors should surface
            raise

        if logs is None:
            return

        if len(logs) > soft_log_limit and a < b:
            mid = (a + b) // 2
            _yield_logs_adaptive(a, mid, depth + 1)
            _yield_logs_adaptive(mid + 1, b, depth + 1)
            return

        for lg in logs:
            liq = _decode_liquidity_from_data(lg.get("data") if isinstance(lg, dict) else getattr(lg, "data", None))
            if liq is None:
                continue
            bn = _to_int(lg.get("blockNumber") if isinstance(lg, dict) else getattr(lg, "blockNumber", None))
            li = _to_int(lg.get("logIndex") if isinstance(lg, dict) else getattr(lg, "logIndex", None))
            if bn is None or li is None:
                continue
            out[(bn, li)] = liq

    def _fetch_with_adaptive_rpc() -> None:
        rpc.configure_log_workload(
            initial_chunk_blocks=int(chunk_blocks),
            max_chunk_blocks=int(max_chunk_blocks),
            reset=False,
        )
        cur = int(start_block)
        cursor_failures = 0
        max_cursor_failures = max(6, 4 * len(rpc.endpoints()))
        while cur <= int(end_block):
            idx, _url, endpoint_span = rpc.pick_endpoint_for_log_range()
            span = max(1, min(int(endpoint_span), int(end_block) - cur + 1))
            to_blk = cur + span - 1
            filt = {
                "fromBlock": hex(int(cur)),
                "toBlock": hex(int(to_blk)),
                "address": pool_checksum,
                "topics": [SWAP_TOPIC0],
            }

            try:
                logs = rpc.call_endpoint_once(idx, "eth_getLogs", [filt])
            except QuarantinedRPCError as exc:
                rpc.note_log_failure(idx, str(exc))
                cursor_failures += 1
                if cursor_failures >= max_cursor_failures:
                    if allow_incomplete_required:
                        cur = to_blk + 1
                        cursor_failures = 0
                        continue
                    raise QuarantinedRPCError(
                        f"Unable to fetch logs for block range {cur}-{to_blk} "
                        f"after {cursor_failures} endpoint attempts: {exc}"
                    ) from exc
                continue

            if logs is None:
                rpc.note_log_failure(idx, "missing eth_getLogs result")
                cursor_failures += 1
                continue
            if not isinstance(logs, list):
                rpc.note_log_failure(idx, f"unexpected eth_getLogs result type: {type(logs).__name__}")
                cursor_failures += 1
                continue
            if len(logs) > soft_log_limit and cur < to_blk:
                # The endpoint answered, but the result is too large for a
                # comfortable margin. Shrink only this endpoint and retry the
                # same cursor with a smaller span.
                rpc.note_log_failure(idx, f"soft log limit exceeded: {len(logs)} > {soft_log_limit}")
                cursor_failures += 1
                continue

            decoded: Dict[Tuple[int, int], int] = {}
            for lg in logs:
                liq = _decode_liquidity_from_data(lg.get("data") if isinstance(lg, dict) else getattr(lg, "data", None))
                if liq is None:
                    continue
                bn = _to_int(lg.get("blockNumber") if isinstance(lg, dict) else getattr(lg, "blockNumber", None))
                li = _to_int(lg.get("logIndex") if isinstance(lg, dict) else getattr(lg, "logIndex", None))
                if bn is None or li is None:
                    continue
                decoded[(bn, li)] = liq

            out.update(decoded)

            if required:
                expected_in_range = {
                    key for key in required if int(cur) <= int(key[0]) <= int(to_blk)
                }
                # Public RPCs occasionally return incomplete log lists without a
                # JSON-RPC error. Keep valid decoded logs from every retry and
                # accept the range once the accumulated map covers the expected
                # subgraph keys.
                missing_required = expected_in_range.difference(out)
                if missing_required:
                    sample = sorted(missing_required)[:3]
                    rpc.note_log_failure(
                        idx,
                        f"incomplete eth_getLogs response: missing {len(missing_required)} expected swap log(s), sample={sample}",
                    )
                    cursor_failures += 1
                    if cursor_failures >= max_cursor_failures:
                        if allow_incomplete_required:
                            cur = to_blk + 1
                            cursor_failures = 0
                            continue
                        raise QuarantinedRPCError(
                            f"Incomplete eth_getLogs responses for block range {cur}-{to_blk}; "
                            f"missing {len(missing_required)} expected swap log(s), sample={sample}"
                        )
                    continue

            rpc.note_log_success(idx, result_count=len(logs), soft_log_limit=int(soft_log_limit))
            lo, hi = politeness_sleep_range
            if hi > 0:
                time.sleep(random.uniform(max(0.0, lo), max(0.0, hi)))
            cur = to_blk + 1
            cursor_failures = 0

    if rpc is not None:
        _fetch_with_adaptive_rpc()
        return out

    cur = int(start_block)
    while cur <= end_block:
        to_blk = min(cur + int(chunk_blocks) - 1, int(end_block))
        _yield_logs_adaptive(cur, to_blk, depth=0)
        cur = to_blk + 1

    return out


def fetch_swap_liquidity_from_receipts(
    w3: Any,
    pool: str,
    swaps: Iterable[Tuple[int, int, str]],
    *,
    rpc: Optional[QuarantinedRPC] = None,
    politeness_sleep_range: Tuple[float, float] = (0.05, 0.15),
) -> Dict[Tuple[int, int], int]:
    """
    Fetch missing Swap.liquidity values from transaction receipts.

    Parameters
    ----------
    w3:
        Web3 instance used when `rpc` is not provided.
    pool:
        Pool address (0x...) whose Swap logs should be decoded.
    swaps:
        Iterable of `(blockNumber, logIndex, transactionHash)` rows for swaps
        whose liquidity is still missing after range `eth_getLogs`.
    rpc:
        Optional quarantine-aware JSON-RPC caller. When provided, receipts are
        fetched with `eth_getTransactionReceipt` through the same endpoint pool.
    politeness_sleep_range:
        Sleep interval (min,max) after each receipt request to reduce public-RPC
        burst pressure.

    Returns
    -------
    dict
        Mapping from `(blockNumber, logIndex)` to decoded Swap.liquidity.

    Notes
    -----
    This is an exact fallback for rare incomplete `eth_getLogs` responses. It is
    intentionally receipt-scoped and sequential: units of work are unique
    transaction hashes, and no parallel requests are issued to avoid amplifying
    rate limits on public endpoints.

    Examples
    --------
    >>> out = fetch_swap_liquidity_from_receipts(object(), "0x0000000000000000000000000000000000000000", [])
    >>> out
    {}
    """
    pool_lower = Web3.to_checksum_address(pool).lower()
    topic0_lower = SWAP_TOPIC0.lower()

    targets_by_tx: Dict[str, Set[Tuple[int, int]]] = {}
    for block_number, log_index, tx_hash in swaps:
        tx = str(tx_hash).strip()
        if not tx or tx.lower() in {"nan", "none"}:
            continue
        targets_by_tx.setdefault(tx, set()).add((int(block_number), int(log_index)))

    def _get_field(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    out: Dict[Tuple[int, int], int] = {}
    for tx_hash, targets in targets_by_tx.items():
        if rpc is not None:
            receipt = rpc.call("eth_getTransactionReceipt", [tx_hash])
        else:
            receipt = w3.eth.get_transaction_receipt(tx_hash)

        if receipt is None:
            continue

        receipt_block = _to_int(_get_field(receipt, "blockNumber"))
        logs = _get_field(receipt, "logs", []) or []
        for lg in logs:
            address = str(_get_field(lg, "address", "")).lower()
            if address != pool_lower:
                continue

            topics = _get_field(lg, "topics", []) or []
            if not topics or _hexish(topics[0]).lower() != topic0_lower:
                continue

            bn = _to_int(_get_field(lg, "blockNumber"))
            if bn is None:
                bn = receipt_block
            li = _to_int(_get_field(lg, "logIndex"))
            if bn is None or li is None:
                continue

            key = (int(bn), int(li))
            if key not in targets:
                continue

            liq = _decode_liquidity_from_data(_get_field(lg, "data"))
            if liq is not None:
                out[key] = liq

        lo, hi = politeness_sleep_range
        if hi > 0:
            time.sleep(random.uniform(max(0.0, lo), max(0.0, hi)))

    return out
