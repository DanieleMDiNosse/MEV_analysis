#!/usr/bin/env python3
"""
data_fetch.py — Subgraph-first Uniswap v3 pool event harvester (RPC-minimized)

What this script does
---------------------
Fetches Swap/Mint/Burn events for a single Uniswap v3 pool over a time window,
computes the pool *running state* before/after each event, and streams the
result to a CSV with a resume-safe checkpoint.

Reliability strategy (why this exists)
--------------------------------------
Public RPC providers often rate-limit or hard-cap `eth_getLogs` queries over
large ranges. The Uniswap v3 subgraph is typically more reliable for the *event
list* (tx hashes, logIndex, timestamps, amounts, ticks, sqrtPriceX96, origin).

This script therefore:
  1) Uses the subgraph for the canonical event stream (swap/mint/burn).
  2) Uses RPC only for fields that are not reliably stored in the subgraph but
     are required for correctness:
       - Swap event `liquidity` (active liquidity after the swap), decoded from
         on-chain Swap logs via `eth_getLogs`.
  3) Leaves gas fields empty by default (use `scripts/add_gas.py` later).

Configuration (no secrets in repo)
---------------------------------
Set endpoints via environment variables (recommended):
  - UNIV3_GRAPH_URL : subgraph GraphQL endpoint
  - MEV_RPC_URLS    : space-separated RPC endpoints (for failover)
  - WEB3_PROVIDER_URI: single RPC endpoint fallback

You can also pass `--graph-url` and `--rpc-urls`.

Output
------
CSV is written to `data/raw/univ3_<POOL>.csv` by default, with schema compatible
with the existing MEV pipeline (e.g. `scripts/mev_collect.py`).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import pandas as pd
import requests
from eth_defi.provider.multi_provider import create_multi_provider_web3
from web3 import Web3

from mev_pipeline.paths import DATA_DIR
from mev_pipeline.validation import ensure_columns
from quarantined_rpc import QuarantinedRPC
from univ3_amounts import to_raw_units
from univ3_checkpoint import load_checkpoint, save_checkpoint_atomic
from univ3_rpc_swap_liquidity import fetch_swap_liquidity_from_receipts, fetch_swap_liquidity_map
from univ3_subgraph_client import (
    Cursor,
    SubgraphClient,
    fetch_pool_state_and_decimals_at_block,
    find_first_event_block,
    merged_event_stream,
)


# ---------------- Defaults (no secrets) ----------------

DEFAULT_GRAPH_URL = "https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v3"
DEFAULT_RPC_URLS = [
    "https://eth.llamarpc.com",
    "https://cloudflare-eth.com",
    "https://ethereum.publicnode.com",
    "https://eth.drpc.org",
    "https://1rpc.io/eth",
    "https://rpc.ankr.com/eth",
    "https://rpc.flashbots.net/fast",
]

DEFAULT_POOL_ADDR = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"  # USDC/WETH 0.05%
DEFAULT_START_TS: Union[int, str] = "2023-01-01T00:00:00Z"
DEFAULT_END_TS: Union[int, str] = "2024-12-31T23:59:59Z"

DEFAULT_SUBGRAPH_PAGE_SIZE = 1000
DEFAULT_SUBGRAPH_MAX_RETRIES = 10
DEFAULT_SUBGRAPH_BACKOFF_BASE_SECONDS = 0.8
DEFAULT_SUBGRAPH_BACKOFF_CAP_SECONDS = 120.0
DEFAULT_FLUSH_EVERY_EVENTS = 10_000
DEFAULT_RPC_SWAP_CHUNK_BLOCKS = 10
DEFAULT_RPC_MAX_SWAP_CHUNK_BLOCKS = 200

Q96 = 1 << 96
_SWAP_TOPIC_HASH = Web3.keccak(text="Swap(address,address,int256,int256,uint160,uint128,int24)").hex()
SWAP_TOPIC0 = _SWAP_TOPIC_HASH if _SWAP_TOPIC_HASH.startswith("0x") else f"0x{_SWAP_TOPIC_HASH}"
LOG_LABEL_WIDTH = 22
ANSI_LIGHT_BLUE = "\033[94m"
ANSI_RESET = "\033[0m"


# ---------------- Small helpers ----------------

def _log_section(title: str) -> None:
    header = f"== {title} =="
    if os.environ.get("NO_COLOR"):
        print(f"\n{header}", flush=True)
    else:
        print(f"\n{ANSI_LIGHT_BLUE}{header}{ANSI_RESET}", flush=True)


def _log_kv(label: str, value: Any) -> None:
    print(f"  {label:<{LOG_LABEL_WIDTH}} {value}", flush=True)


def _log_status(status: str, subject: str, detail: str = "") -> None:
    suffix = f"  {detail}" if detail else ""
    print(f"  [{status:<4}] {subject}{suffix}", flush=True)


def _short_endpoint_name(url: str) -> str:
    """Return a non-secret endpoint label for progress messages."""
    try:
        parsed = urlparse(str(url))
        return parsed.netloc or str(url)
    except Exception:
        return str(url)


def _rpc_probe_call(url: str, method: str, params: List[Any], *, timeout: float) -> Tuple[bool, Any, str]:
    """Run one lightweight JSON-RPC probe and return `(ok, result, reason)`."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    try:
        response = requests.post(url, json=payload, timeout=float(timeout))
    except requests.RequestException as exc:
        return False, None, f"{exc.__class__.__name__}: {exc}"

    if response.status_code == 429:
        return False, None, "HTTP 429 rate-limited"
    if response.status_code >= 400:
        return False, None, f"HTTP {response.status_code}"

    try:
        data = response.json()
    except ValueError:
        snippet = response.text.replace("\n", " ").strip()[:120]
        return False, None, f"non-JSON response: {snippet!r}"

    if data.get("error") is not None:
        err = data["error"]
        return False, None, f"JSON-RPC error {err.get('code')}: {err.get('message')}"
    if "result" not in data:
        return False, None, "missing JSON-RPC result"
    return True, data["result"], ""


def _parse_chain_id(value: Any) -> Optional[int]:
    """Parse an `eth_chainId` result into an integer, returning None on failure."""
    try:
        if isinstance(value, str):
            return int(value, 16) if value.startswith("0x") else int(value)
        return int(value)
    except Exception:
        return None


def preflight_rpc_urls(
    rpc_urls: str,
    *,
    pool: str,
    probe_block: Optional[int],
    timeout_seconds: float = 8.0,
) -> str:
    """
    Filter RPC endpoints with a cheap mainnet and log-query preflight.

    Parameters
    ----------
    rpc_urls:
        Space-separated RPC endpoint URLs from the CLI or environment.
    pool:
        Pool address used in the `eth_getLogs` probe.
    probe_block:
        Historical block to probe with `eth_getLogs`. If None, the latest block
        is used. A single-block query is intentionally small.
    timeout_seconds:
        Per-request timeout for each probe call.

    Returns
    -------
    str
        Space-separated endpoint URLs that passed all probes.

    Notes
    -----
    Each endpoint must return Ethereum mainnet `eth_chainId == 1`, answer
    `web3_clientVersion` for the downstream Web3 provider, and accept a tiny
    `eth_getLogs` request for the target pool. This cannot prove an endpoint
    will survive every later historical range query, but it filters endpoints
    that are immediately unusable for this script's workload. Endpoint messages
    use hostnames only so API keys are not printed.

    Examples
    --------
    >>> callable(preflight_rpc_urls)
    True
    """
    urls: List[str] = []
    seen = set()
    for raw in str(rpc_urls).split():
        url = raw.strip()
        if not url or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    if not urls:
        raise RuntimeError("No RPC endpoints were provided.")

    _log_section("RPC preflight")
    _log_kv("Endpoints provided", len(urls))
    _log_kv("Probe block", "latest" if probe_block is None else f"{int(probe_block):,}")
    kept: List[str] = []
    dropped: List[Tuple[str, str]] = []

    for url in urls:
        short = _short_endpoint_name(url)

        ok, chain_id_raw, reason = _rpc_probe_call(url, "eth_chainId", [], timeout=timeout_seconds)
        if not ok:
            dropped.append((short, f"eth_chainId failed: {reason}"))
            continue
        chain_id = _parse_chain_id(chain_id_raw)
        if chain_id != 1:
            dropped.append((short, f"wrong chain_id={chain_id!r}"))
            continue

        ok, _, reason = _rpc_probe_call(url, "web3_clientVersion", [], timeout=timeout_seconds)
        if not ok:
            dropped.append((short, f"web3_clientVersion failed: {reason}"))
            continue

        if probe_block is None:
            ok, block_raw, reason = _rpc_probe_call(url, "eth_blockNumber", [], timeout=timeout_seconds)
            if not ok:
                dropped.append((short, f"eth_blockNumber failed: {reason}"))
                continue
            try:
                block_number = int(str(block_raw), 16) if str(block_raw).startswith("0x") else int(block_raw)
            except Exception:
                dropped.append((short, f"invalid eth_blockNumber result: {block_raw!r}"))
                continue
        else:
            block_number = int(probe_block)

        # A single-block log query checks that the endpoint accepts the method
        # and can serve historical logs near the requested window.
        block_hex = hex(max(0, block_number))
        log_filter = {
            "address": Web3.to_checksum_address(pool),
            "fromBlock": block_hex,
            "toBlock": block_hex,
            "topics": [SWAP_TOPIC0],
        }
        ok, logs_raw, reason = _rpc_probe_call(url, "eth_getLogs", [log_filter], timeout=timeout_seconds)
        if not ok:
            dropped.append((short, f"eth_getLogs failed: {reason}"))
            continue
        if not isinstance(logs_raw, list):
            dropped.append((short, f"eth_getLogs returned {type(logs_raw).__name__}, expected list"))
            continue

        kept.append(url)

    if dropped:
        _log_kv("Dropped endpoints", len(dropped))
    for short, reason in dropped:
        _log_status("DROP", short, reason)
    if kept:
        _log_kv("Kept endpoints", len(kept))
    for url in kept:
        _log_status("KEEP", _short_endpoint_name(url))

    if not kept:
        raise RuntimeError(
            "No usable Ethereum mainnet RPC endpoints passed preflight. "
            "Provide at least one reliable archive-capable endpoint via --rpc-urls or MEV_RPC_URLS."
        )

    _log_kv("Result", f"kept {len(kept)}/{len(urls)} endpoint(s)")
    return " ".join(kept)

def to_unix(ts: Union[int, str, _dt.datetime, pd.Timestamp]) -> int:
    """
    Convert a timestamp input to UNIX seconds (UTC).

    Parameters
    ----------
    ts:
        Either an int (already UNIX seconds) or a datetime-like / ISO8601 string.

    Returns
    -------
    int
        UNIX timestamp in seconds.

    Notes
    -----
    Uses pandas parsing for ISO8601 strings and timezone normalization.

    Examples
    --------
    >>> to_unix(0)
    0
    """
    if isinstance(ts, int):
        return ts
    if isinstance(ts, str):
        s = ts.strip()
        if s.lstrip("-").isdigit():
            return int(s)
        return int(pd.to_datetime(s, utc=True).value // 10**9)
    return int(pd.to_datetime(ts, utc=True).value // 10**9)


def checksum_or_none(addr: Optional[str]) -> Optional[str]:
    """
    Normalize an address string to EIP-55 checksum (or return None).

    Parameters
    ----------
    addr:
        Address string (0x...) or None.

    Returns
    -------
    str | None
        Checksum address if parseable, else None.

    Notes
    -----
    Subgraph fields are often lowercase; downstream datasets in this repo use
    checksum addresses.

    Examples
    --------
    >>> checksum_or_none(None) is None
    True
    """
    if addr is None:
        return None
    a = str(addr)
    if not a.startswith("0x") or len(a) != 42:
        return a
    try:
        return Web3.to_checksum_address(a)
    except Exception:
        return a


def virt_x(L: int, sqrtP_x96: int) -> Optional[int]:
    """
    Compute virtual reserve x = L / sqrt(P) in Q64.96 convention.

    Parameters
    ----------
    L:
        Active liquidity (uint128 as int).
    sqrtP_x96:
        sqrtPriceX96 (Q64.96) as int.

    Returns
    -------
    int | None
        Virtual x reserve in token0 raw units (approx), or None if sqrt is zero.

    Notes
    -----
    This is a v2-like virtual reserve mapping used throughout the repo.

    Examples
    --------
    >>> virt_x(1, 1 << 96)  # sqrtP=1.0 in Q96
    1
    """
    if not sqrtP_x96:
        return None
    return (int(L) * Q96) // int(sqrtP_x96)


def virt_y(L: int, sqrtP_x96: int) -> Optional[int]:
    """
    Compute virtual reserve y = L * sqrt(P) in Q64.96 convention.

    Parameters
    ----------
    L:
        Active liquidity (uint128 as int).
    sqrtP_x96:
        sqrtPriceX96 (Q64.96) as int.

    Returns
    -------
    int | None
        Virtual y reserve in token1 raw units (approx), or None if sqrt is zero.

    Notes
    -----
    This is a v2-like virtual reserve mapping used throughout the repo.

    Examples
    --------
    >>> virt_y(1, 1 << 96)  # sqrtP=1.0 in Q96
    1
    """
    if not sqrtP_x96:
        return None
    return (int(L) * int(sqrtP_x96)) // Q96


def ensure_schema_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure output schema columns exist (stability for downstream scripts).

    Parameters
    ----------
    df:
        DataFrame containing event rows.

    Returns
    -------
    pd.DataFrame
        Same DataFrame, with missing columns added (filled with None).

    Notes
    -----
    This keeps the dataset compatible with existing CSV readers and scripts.

    Examples
    --------
    >>> import pandas as pd
    >>> out = ensure_schema_columns(pd.DataFrame([{\"eventType\":\"Swap\",\"blockNumber\":1,\"logIndex\":0,\"timestamp\":0,\"transactionHash\":\"0x\"}]))
    >>> \"L_before\" in out.columns
    True
    """
    cols = [
        "eventType",
        "blockNumber",
        "logIndex",
        "timestamp",
        "transactionHash",
        "gasUsed",
        "gasPrice",
        "effectiveGasPrice",
        "origin",
        "sender",
        "owner",
        "recipient",
        "amount0",
        "amount1",
        "sqrtPriceX96_event",
        "tick_event",
        "liquidityAfter_event",
        "tickLower",
        "tickUpper",
        "liquidityDelta",
        "L_before",
        "sqrt_before",
        "tick_before",
        "x_before",
        "y_before",
        "L_after",
        "sqrt_after",
        "tick_after",
        "x_after",
        "y_after",
        "affectsActive",
        "deltaL_applied",
    ]
    ensure_columns(df, cols, fill_value=None)
    return df[cols]


def compute_running_state(
    df: pd.DataFrame, cur_L: int, cur_sqrt: int, cur_tick: int
) -> Tuple[pd.DataFrame, int, int, int]:
    """
    Compute running state columns (before/after) for an ordered event DataFrame.

    Parameters
    ----------
    df:
        DataFrame sorted by (blockNumber, logIndex), containing event rows.
    cur_L, cur_sqrt, cur_tick:
        Initial pool state at the block immediately before the first row.

    Returns
    -------
    (df, new_L, new_sqrt, new_tick):
        DataFrame with derived columns filled, and the final pool state after
        processing all rows.

    Notes
    -----
    - For Mint/Burn, active liquidity changes only if the current tick is inside
      [tickLower, tickUpper).
    - For Swap, active liquidity is set from Swap.liquidityAfter_event, and
      sqrt/tick are set from the swap event.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame([{\"eventType\":\"Mint\",\"blockNumber\":1,\"logIndex\":0,\"tickLower\":0,\"tickUpper\":10,\"liquidityDelta\":5}]).sort_values([\"blockNumber\",\"logIndex\"])
    >>> df2, L2, sp2, tk2 = compute_running_state(df, cur_L=1, cur_sqrt=1<<96, cur_tick=5)
    >>> int(df2.iloc[0][\"L_after\"]) == 6
    True
    """
    pre_L: List[int] = []
    pre_sqrt: List[int] = []
    pre_tick: List[int] = []
    post_L: List[int] = []
    post_sqrt: List[int] = []
    post_tick: List[int] = []
    x_before: List[Optional[int]] = []
    y_before: List[Optional[int]] = []
    x_after: List[Optional[int]] = []
    y_after: List[Optional[int]] = []
    affects_active: List[Optional[bool]] = []
    delta_applied: List[Optional[int]] = []

    curL, curSP, curTk = int(cur_L), int(cur_sqrt), int(cur_tick)

    for _, row in df.iterrows():
        etype = row["eventType"]

        pre_L.append(curL)
        pre_sqrt.append(curSP)
        pre_tick.append(curTk)
        x_before.append(virt_x(curL, curSP))
        y_before.append(virt_y(curL, curSP))

        if etype in ("Mint", "Burn"):
            hit = bool(int(row["tickLower"]) <= curTk < int(row["tickUpper"]))
            affects_active.append(hit)
            dL = int(row["liquidityDelta"]) if hit else 0
            delta_applied.append(int(dL))
            curL = curL + dL
            post_L.append(curL)
            post_sqrt.append(curSP)
            post_tick.append(curTk)
        else:  # Swap
            affects_active.append(None)
            delta_applied.append(None)

            liq_after = row.get("liquidityAfter_event")
            if liq_after is None or (isinstance(liq_after, float) and pd.isna(liq_after)):
                raise ValueError("Missing liquidityAfter_event for Swap row; cannot compute running state.")

            curL = int(liq_after)
            curSP = int(row["sqrtPriceX96_event"])
            curTk = int(row["tick_event"])

            post_L.append(curL)
            post_sqrt.append(curSP)
            post_tick.append(curTk)

        x_after.append(virt_x(post_L[-1], post_sqrt[-1]))
        y_after.append(virt_y(post_L[-1], post_sqrt[-1]))

    df["L_before"] = pre_L
    df["sqrt_before"] = pre_sqrt
    df["tick_before"] = pre_tick
    df["x_before"] = x_before
    df["y_before"] = y_before
    df["L_after"] = post_L
    df["sqrt_after"] = post_sqrt
    df["tick_after"] = post_tick
    df["x_after"] = x_after
    df["y_after"] = y_after
    df["affectsActive"] = affects_active
    df["deltaL_applied"] = delta_applied

    return df, int(curL), int(curSP), int(curTk)


def csv_append(df: pd.DataFrame, path: str) -> None:
    """
    Append a DataFrame to a CSV file (writes header only once).

    Parameters
    ----------
    df:
        DataFrame to append.
    path:
        Target CSV path.

    Returns
    -------
    None

    Notes
    -----
    The header is written only if the target file does not exist.

    Examples
    --------
    >>> import pandas as pd
    >>> csv_append(pd.DataFrame([{\"a\":1}]), \"/tmp/example_append.csv\")
    """
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def _tail_last_csv_row(path: str) -> Optional[Dict[str, str]]:
    """
    Read the last non-empty row of a CSV (no pandas, O(1) seek).

    Parameters
    ----------
    path:
        CSV file path.

    Returns
    -------
    dict | None
        Mapping column->string value for the last row, or None if file has no data rows.

    Notes
    -----
    Assumes fields are simple (no embedded newlines/commas). This holds for the
    datasets produced by this repo.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None

    with open(path, "rb") as fh:
        header = fh.readline().decode("utf-8").rstrip("\n")
        cols = header.split(",")
        # seek from end to find last newline
        fh.seek(0, os.SEEK_END)
        end = fh.tell()
        if end <= len(header) + 1:
            return None
        # read last up to 64k bytes
        read_size = min(65_536, end)
        fh.seek(end - read_size)
        chunk = fh.read(read_size)
        lines = chunk.splitlines()
        if not lines:
            return None
        # last line might be empty if file ends with newline
        last = lines[-1].decode("utf-8").strip()
        if not last and len(lines) >= 2:
            last = lines[-2].decode("utf-8").strip()
        if not last:
            return None
        values = last.split(",")
        if len(values) != len(cols):
            return None
        return dict(zip(cols, values))


def _count_csv_event_types(path: str) -> Tuple[int, Dict[str, int]]:
    """
    Count rows and event types in an existing output CSV.

    Parameters
    ----------
    path:
        CSV path produced by this script.

    Returns
    -------
    tuple[int, dict[str, int]]
        Total data rows and counts for `Swap`, `Mint`, and `Burn` rows.

    Notes
    -----
    This is used only on resume. The historical query window is fixed, so the
    counts are stable per-entity offsets into the timestamp-ordered subgraph
    result. Reading only `eventType` keeps the scan cheap relative to a network
    resume that would otherwise re-scan hundreds of subgraph pages.
    """
    counts = {"Swap": 0, "Mint": 0, "Burn": 0}
    total = 0
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return total, counts

    for chunk in pd.read_csv(path, usecols=["eventType"], chunksize=200_000):
        values = chunk["eventType"].value_counts(dropna=False)
        for name in counts:
            counts[name] += int(values.get(name, 0))
        total += int(len(chunk))
    return total, counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    Parse CLI arguments.

    Parameters
    ----------
    argv:
        Optional argv list (defaults to sys.argv).

    Returns
    -------
    argparse.Namespace
        Parsed arguments.

    Notes
    -----
    Defaults are chosen to make `python scripts/data_fetch.py` runnable without
    extra flags (endpoints can be set via env vars).

    Examples
    --------
    >>> ns = parse_args([\"--pool\", \"0x0000000000000000000000000000000000000000\"])
    >>> hasattr(ns, \"pool\")
    True
    """
    p = argparse.ArgumentParser(description="Subgraph-first Uniswap v3 pool harvester (CSV + checkpoint)")
    p.add_argument("--pool", default=DEFAULT_POOL_ADDR, help="Pool address (0x...)")
    p.add_argument("--start-ts", default=DEFAULT_START_TS, help="Start timestamp (unix seconds or ISO8601)")
    p.add_argument("--end-ts", default=DEFAULT_END_TS, help="End timestamp (unix seconds or ISO8601)")

    p.add_argument(
        "--graph-url",
        default=os.environ.get("UNIV3_GRAPH_URL", "").strip() or DEFAULT_GRAPH_URL,
        help="Subgraph GraphQL endpoint (env: UNIV3_GRAPH_URL)",
    )
    p.add_argument(
        "--rpc-urls",
        default=(os.environ.get("MEV_RPC_URLS") or os.environ.get("WEB3_PROVIDER_URI") or "").strip()
        or " ".join(DEFAULT_RPC_URLS),
        help="Space-separated RPC URLs (env: MEV_RPC_URLS or WEB3_PROVIDER_URI)",
    )

    p.add_argument(
        "--out-csv",
        default=str(DATA_DIR / "raw" / f"univ3_{DEFAULT_POOL_ADDR}.csv"),
        help="Output CSV path",
    )
    p.add_argument(
        "--checkpoint",
        default=str(DATA_DIR / "checkpoints" / "univ3_checkpoint.json"),
        help="Checkpoint JSON path",
    )

    p.add_argument("--subgraph-page-size", type=int, default=DEFAULT_SUBGRAPH_PAGE_SIZE)
    p.add_argument(
        "--subgraph-max-retries",
        type=int,
        default=DEFAULT_SUBGRAPH_MAX_RETRIES,
        help="Maximum subgraph retry attempts for transient failures.",
    )
    p.add_argument(
        "--subgraph-backoff-base-seconds",
        type=float,
        default=DEFAULT_SUBGRAPH_BACKOFF_BASE_SECONDS,
        help="Base delay for subgraph exponential backoff.",
    )
    p.add_argument(
        "--subgraph-backoff-cap-seconds",
        type=float,
        default=DEFAULT_SUBGRAPH_BACKOFF_CAP_SECONDS,
        help="Maximum subgraph retry delay; use 0 to disable the cap.",
    )
    p.add_argument("--flush-every-events", type=int, default=DEFAULT_FLUSH_EVERY_EVENTS)
    p.add_argument("--rpc-swap-log-chunk-blocks", type=int, default=DEFAULT_RPC_SWAP_CHUNK_BLOCKS)
    p.add_argument(
        "--rpc-max-swap-log-chunk-blocks",
        type=int,
        default=DEFAULT_RPC_MAX_SWAP_CHUNK_BLOCKS,
        help="Maximum adaptive eth_getLogs block span per RPC endpoint.",
    )
    p.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=15.0,
        help="Print a progress heartbeat while streaming events (0 disables).",
    )
    p.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="If >0, stop after writing this many events (debug/smoke runs).",
    )
    p.add_argument(
        "--strict-amount-conversion",
        action="store_true",
        default=True,
        help="Require exact BigDecimal->raw conversion using token decimals (recommended).",
    )
    p.add_argument(
        "--no-strict-amount-conversion",
        action="store_false",
        dest="strict_amount_conversion",
        help="Truncate BigDecimal->raw conversion toward zero if not integral (not recommended).",
    )

    args = p.parse_args(argv)
    if int(args.subgraph_max_retries) < 1:
        p.error("--subgraph-max-retries must be >= 1")
    if float(args.subgraph_backoff_base_seconds) < 0:
        p.error("--subgraph-backoff-base-seconds must be >= 0")
    if float(args.subgraph_backoff_cap_seconds) < 0:
        p.error("--subgraph-backoff-cap-seconds must be >= 0")

    # Make output paths pool-dependent unless user explicitly set them.
    pool_checksum = Web3.to_checksum_address(args.pool)
    pool_lower = pool_checksum.lower()
    if args.out_csv.endswith(f"univ3_{DEFAULT_POOL_ADDR}.csv"):
        args.out_csv = str(DATA_DIR / "raw" / f"univ3_{pool_lower}.csv")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Main entry point.

    Parameters
    ----------
    argv:
        Optional argv list (defaults to sys.argv).

    Returns
    -------
    None

    Notes
    -----
    Intended usage is via environment variables:
      - UNIV3_GRAPH_URL
      - MEV_RPC_URLS

    Examples
    --------
    >>> isinstance(main, object)
    True
    """
    args = parse_args(argv)

    pool_checksum = Web3.to_checksum_address(args.pool)
    pool_lower = pool_checksum.lower()
    start_ts = to_unix(args.start_ts)
    end_ts = to_unix(args.end_ts)
    if end_ts < start_ts:
        raise ValueError("end-ts must be >= start-ts")

    out_csv = str(Path(args.out_csv))
    ckpt_path = str(Path(args.checkpoint))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)

    # Print config first so the user sees something immediately.
    _log_section("Run configuration")
    _log_kv("Pool", pool_checksum)
    _log_kv(
        "Window",
        f"{pd.to_datetime(start_ts, unit='s', utc=True)} -> "
        f"{pd.to_datetime(end_ts, unit='s', utc=True)}",
    )
    _log_kv("Graph endpoint", _short_endpoint_name(args.graph_url))
    _log_kv("RPC endpoints", f"{len(args.rpc_urls.split())} provided")
    _log_kv("Output CSV", out_csv)
    _log_kv("Checkpoint", ckpt_path)
    _log_kv("Subgraph page size", f"{int(args.subgraph_page_size):,}")
    _log_kv(
        "Subgraph retries",
        (
            f"{int(args.subgraph_max_retries):,} max; "
            f"base {float(args.subgraph_backoff_base_seconds):.1f}s; "
            f"cap {float(args.subgraph_backoff_cap_seconds):.1f}s"
        ),
    )
    _log_kv("Flush size", f"{int(args.flush_every_events):,} events")
    _log_kv("RPC initial chunk", f"{int(args.rpc_swap_log_chunk_blocks):,} block(s)")
    _log_kv("RPC max chunk", f"{int(args.rpc_max_swap_log_chunk_blocks):,} block(s)")

    # Subgraph + RPC setup
    sg = SubgraphClient(
        args.graph_url,
        max_retries=int(args.subgraph_max_retries),
        backoff_base=float(args.subgraph_backoff_base_seconds),
        backoff_cap=float(args.subgraph_backoff_cap_seconds),
    )
    _log_section("Subgraph probe")
    first_event_block_hint = find_first_event_block(sg, pool_lower, start_ts)
    if first_event_block_hint is None:
        _log_status("STOP", "No events found in the requested window")
        return
    _log_kv("First event block", f"{int(first_event_block_hint):,}")

    filtered_rpc_urls = preflight_rpc_urls(
        args.rpc_urls,
        pool=pool_checksum,
        probe_block=int(first_event_block_hint),
    )
    _log_section("RPC connection")
    _log_status("RUN", "Connecting to filtered RPC endpoints")
    w3 = create_multi_provider_web3(filtered_rpc_urls, request_kwargs={"timeout": 60.0})
    if w3.eth.chain_id != 1:
        raise RuntimeError(f"Connected chain is not Ethereum mainnet (chain_id={w3.eth.chain_id}).")
    _log_status("OK", "RPC connected", "Ethereum mainnet")

    # Quarantine-aware direct JSON-RPC caller used for eth_getLogs (swap liquidity).
    # This avoids repeatedly hitting an endpoint that returns HTTP 429/Retry-After.
    rpc = QuarantinedRPC(
        filtered_rpc_urls.split(),
        initial_log_chunk_blocks=int(args.rpc_swap_log_chunk_blocks),
        max_log_chunk_blocks=int(args.rpc_max_swap_log_chunk_blocks),
    )

    ckpt = load_checkpoint(ckpt_path)

    # Resume-safe cursors and running state.
    cur_swap = Cursor()
    cur_mint = Cursor()
    cur_burn = Cursor()
    cur_L: Optional[int] = None
    cur_sqrt: Optional[int] = None
    cur_tick: Optional[int] = None
    token0_decimals: Optional[int] = None
    token1_decimals: Optional[int] = None
    events_written = 0
    last_written_key: Optional[Tuple[int, int]] = None
    csv_event_counts: Optional[Dict[str, int]] = None

    def ckpt_matches(c: Dict[str, Any]) -> bool:
        return (
            c.get("ckpt_version") == 2
            and str(c.get("pool", "")).lower() == pool_lower
            and int(c.get("start_ts", -1)) == int(start_ts)
            and int(c.get("end_ts", -1)) == int(end_ts)
            and str(c.get("graph_url", "")).strip() == str(args.graph_url).strip()
        )

    resuming = bool(ckpt and ckpt_matches(ckpt))

    _log_section("Checkpoint")
    if resuming:
        _log_kv("Mode", "resume")
        cur_swap.last_id = str(ckpt.get("cursor", {}).get("swap_last_id", "") or "")
        cur_mint.last_id = str(ckpt.get("cursor", {}).get("mint_last_id", "") or "")
        cur_burn.last_id = str(ckpt.get("cursor", {}).get("burn_last_id", "") or "")
        cur_swap.offset = int(ckpt.get("cursor", {}).get("swap_offset", 0) or 0)
        cur_mint.offset = int(ckpt.get("cursor", {}).get("mint_offset", 0) or 0)
        cur_burn.offset = int(ckpt.get("cursor", {}).get("burn_offset", 0) or 0)
        cur_L = int(ckpt["cur_L"])
        cur_sqrt = int(ckpt["cur_sqrt"])
        cur_tick = int(ckpt["cur_tick"])
        token0_decimals = ckpt.get("token0_decimals")
        token1_decimals = ckpt.get("token1_decimals")
        events_written = int(ckpt.get("events_written", 0))
        if ckpt.get("last_written", None):
            lw = ckpt["last_written"]
            try:
                last_written_key = (int(lw["blockNumber"]), int(lw["logIndex"]))
            except Exception:
                last_written_key = None
    else:
        _log_kv("Mode", "start fresh")
        # Avoid accidentally appending to an old output file from a different run.
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            ts = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            bak = out_csv + f".bak_{ts}"
            os.replace(out_csv, bak)
            _log_status("WARN", "Existing output moved aside", bak)
        # Same for a mismatching checkpoint (keep it for debugging).
        if ckpt and os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 0:
            ts = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            bak = ckpt_path + f".bak_{ts}"
            os.replace(ckpt_path, bak)
            _log_status("WARN", "Existing checkpoint moved aside", bak)

    # If resuming, prefer the last row of the CSV as the source of truth for the
    # last-written key and state. This protects against crashes between CSV append
    # and checkpoint save.
    if resuming:
        if not os.path.exists(out_csv):
            if events_written == 0:
                # Checkpoint was saved before any rows were written (e.g., crash
                # during first flush).  Safe to treat as a fresh start.
                _log_status("WARN", "Checkpoint has 0 events and CSV is missing", "restarting fresh")
                resuming = False
            else:
                raise RuntimeError("Checkpoint exists but output CSV is missing; cannot resume safely.")

        csv_rows, csv_event_counts = _count_csv_event_types(out_csv)
        if csv_rows != events_written:
            _log_status(
                "WARN",
                "CSV/checkpoint row count mismatch",
                f"CSV has {csv_rows:,}; checkpoint has {events_written:,}; using CSV",
            )
            events_written = int(csv_rows)

        # New checkpoints persist these offsets. Older checkpoints and
        # CSV-ahead-of-checkpoint crash states can derive them from the CSV
        # because the 2023 historical event window is stable.
        if csv_event_counts:
            csv_offsets = (
                int(csv_event_counts.get("Swap", 0)),
                int(csv_event_counts.get("Mint", 0)),
                int(csv_event_counts.get("Burn", 0)),
            )
            ckpt_offsets = (int(cur_swap.offset), int(cur_mint.offset), int(cur_burn.offset))
            if ckpt_offsets == (0, 0, 0) or sum(ckpt_offsets) != int(events_written):
                cur_swap.offset, cur_mint.offset, cur_burn.offset = csv_offsets
            _log_kv(
                "Resume offsets",
                (
                    f"Swap={cur_swap.offset:,}, "
                    f"Mint={cur_mint.offset:,}, Burn={cur_burn.offset:,}"
                ),
            )

        last_row = _tail_last_csv_row(out_csv)
        if last_row:
            try:
                file_key = (int(last_row["blockNumber"]), int(last_row["logIndex"]))
                file_L = int(last_row["L_after"])
                file_sqrt = int(last_row["sqrt_after"])
                file_tick = int(last_row["tick_after"])
                if last_written_key is None or file_key > last_written_key:
                    last_written_key = file_key
                    cur_L, cur_sqrt, cur_tick = file_L, file_sqrt, file_tick
                _log_kv("Last CSV row", f"block={file_key[0]:,}, logIndex={file_key[1]} (state recovered)")
            except Exception:
                pass

    if token0_decimals is None or token1_decimals is None or cur_L is None or cur_sqrt is None or cur_tick is None:
        # Initialize state/decimals from subgraph (fallback to RPC if needed).
        first_block = first_event_block_hint
        if first_block is None:
            _log_status("STOP", "No events found in the requested window")
            return
        prev_block = max(int(first_block) - 1, 0)
        _log_section("Initial pool state")
        _log_kv("State block", f"{prev_block:,}")
        _log_kv("First event block", f"{int(first_block):,}")

        try:
            st = fetch_pool_state_and_decimals_at_block(sg, pool_lower, prev_block)
            cur_L, cur_sqrt, cur_tick = st.liquidity, st.sqrt_price_x96, st.tick
            token0_decimals, token1_decimals = st.token0_decimals, st.token1_decimals
        except Exception as exc:
            _log_status("WARN", "Subgraph pool-at-block query failed", str(exc))
            _log_status("RUN", "Falling back to RPC calls")
            # RPC fallback: slot0/liquidity at prev_block
            POOL_STATE_ABI = [
                {
                    "name": "slot0",
                    "inputs": [],
                    "outputs": [
                        {"type": "uint160", "name": "sqrtPriceX96"},
                        {"type": "int24", "name": "tick"},
                        {"type": "uint16", "name": "observationIndex"},
                        {"type": "uint16", "name": "observationCardinality"},
                        {"type": "uint16", "name": "observationCardinalityNext"},
                        {"type": "uint8", "name": "feeProtocol"},
                        {"type": "bool", "name": "unlocked"},
                    ],
                    "stateMutability": "view",
                    "type": "function",
                },
                {
                    "name": "liquidity",
                    "inputs": [],
                    "outputs": [{"type": "uint128"}],
                    "stateMutability": "view",
                    "type": "function",
                },
            ]
            state_c = w3.eth.contract(address=pool_checksum, abi=POOL_STATE_ABI)
            s0 = state_c.functions.slot0().call(block_identifier=prev_block)
            L0 = state_c.functions.liquidity().call(block_identifier=prev_block)
            cur_sqrt, cur_tick, cur_L = int(s0[0]), int(s0[1]), int(L0)

            # decimals fallback: token0/token1 decimals
            POOL_INFO_ABI = [
                {
                    "inputs": [],
                    "name": "token0",
                    "outputs": [{"internalType": "address", "name": "", "type": "address"}],
                    "stateMutability": "view",
                    "type": "function",
                },
                {
                    "inputs": [],
                    "name": "token1",
                    "outputs": [{"internalType": "address", "name": "", "type": "address"}],
                    "stateMutability": "view",
                    "type": "function",
                },
            ]
            ERC20_DECIMALS_ABI = [
                {
                    "inputs": [],
                    "name": "decimals",
                    "outputs": [{"internalType": "uint8", "name": "", "type": "uint8"}],
                    "stateMutability": "view",
                    "type": "function",
                }
            ]
            pool_contract = w3.eth.contract(address=pool_checksum, abi=POOL_INFO_ABI)
            t0 = pool_contract.functions.token0().call()
            t1 = pool_contract.functions.token1().call()
            token0_decimals = int(w3.eth.contract(address=t0, abi=ERC20_DECIMALS_ABI).functions.decimals().call())
            token1_decimals = int(w3.eth.contract(address=t1, abi=ERC20_DECIMALS_ABI).functions.decimals().call())

        # Start fresh: write a new checkpoint header (does not overwrite CSV).
        ckpt = {
            "ckpt_version": 2,
            "pool": pool_lower,
            "start_ts": int(start_ts),
            "end_ts": int(end_ts),
            "graph_url": str(args.graph_url).strip(),
            "out_csv": out_csv,
            "token0_decimals": int(token0_decimals) if token0_decimals is not None else None,
            "token1_decimals": int(token1_decimals) if token1_decimals is not None else None,
            "cur_L": int(cur_L),
            "cur_sqrt": int(cur_sqrt),
            "cur_tick": int(cur_tick),
            "cursor": {
                "swap_last_id": "",
                "mint_last_id": "",
                "burn_last_id": "",
                "swap_offset": 0,
                "mint_offset": 0,
                "burn_offset": 0,
            },
            "events_written": int(events_written),
            "last_written": None,
            "updated_at": int(time.time()),
        }
        save_checkpoint_atomic(ckpt_path, ckpt)

    assert cur_L is not None and cur_sqrt is not None and cur_tick is not None
    assert token0_decimals is not None and token1_decimals is not None

    # Stream and flush
    buf: List[Dict[str, Any]] = []
    t0 = time.time()
    last_print = t0
    last_heartbeat = t0
    heartbeat_s = float(args.heartbeat_seconds or 0.0)
    streamed_total = 0
    flush_count = 0

    stream = merged_event_stream(
        sg,
        pool_lower,
        int(start_ts),
        int(end_ts),
        int(args.subgraph_page_size),
        cur_swap,
        cur_mint,
        cur_burn,
    )

    def flush_buffer() -> None:
        nonlocal buf, cur_L, cur_sqrt, cur_tick, events_written, last_written_key, last_print, flush_count

        if not buf:
            return

        # Convert buffer to DataFrame and enforce ordering.
        df = pd.DataFrame(buf)
        df = df.sort_values(["blockNumber", "logIndex"]).reset_index(drop=True)
        # Defensive: subgraph paging glitches can yield duplicates. A pool log is
        # uniquely identified by (blockNumber, logIndex).
        df = df.drop_duplicates(subset=["blockNumber", "logIndex"], keep="first").reset_index(drop=True)

        flush_count += 1
        _log_section(f"Flush {flush_count}")
        _log_kv("Buffered events", f"{len(df):,}")
        _log_kv(
            "Block range",
            f"{int(df['blockNumber'].min()):,} -> {int(df['blockNumber'].max()):,}",
        )

        # Skip anything already written (resume robustness).
        if last_written_key is not None:
            b0, l0 = last_written_key
            mask = (df["blockNumber"] > b0) | ((df["blockNumber"] == b0) & (df["logIndex"] > l0))
            df = df.loc[mask].reset_index(drop=True)
            if df.empty:
                buf = []
                return

        # Normalize addresses.
        for col in ("origin", "sender", "recipient", "owner"):
            if col in df.columns:
                df[col] = df[col].map(checksum_or_none)

        # Convert BigDecimal amounts -> raw units (ints).
        def _conv_amount0(x: Any) -> Optional[int]:
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return None
            return to_raw_units(str(x), int(token0_decimals), strict=bool(args.strict_amount_conversion))

        def _conv_amount1(x: Any) -> Optional[int]:
            if x is None or (isinstance(x, float) and pd.isna(x)):
                return None
            return to_raw_units(str(x), int(token1_decimals), strict=bool(args.strict_amount_conversion))

        df["amount0"] = df["amount0"].map(_conv_amount0)
        df["amount1"] = df["amount1"].map(_conv_amount1)

        # Fill Swap liquidity via RPC logs (required for running-state).
        swaps = df["eventType"] == "Swap"
        if swaps.any():
            start_block = int(df.loc[swaps, "blockNumber"].min())
            end_block = int(df.loc[swaps, "blockNumber"].max())
            n_swaps = int(swaps.sum())
            expected_swap_keys = {
                (int(r.blockNumber), int(r.logIndex))
                for r in df.loc[swaps, ["blockNumber", "logIndex"]].itertuples(index=False)
            }
            _log_status(
                "RUN",
                "Fetch swap liquidity",
                f"{n_swaps:,} swaps, blocks {start_block:,} -> {end_block:,}",
            )
            liq_map = fetch_swap_liquidity_map(
                w3,
                pool_checksum,
                start_block,
                end_block,
                chunk_blocks=int(args.rpc_swap_log_chunk_blocks),
                max_chunk_blocks=int(args.rpc_max_swap_log_chunk_blocks),
                rpc=rpc,
                required_keys=expected_swap_keys,
                allow_incomplete_required=True,
            )
            # IMPORTANT: keep dtype=object to avoid float rounding of huge uint128 values.
            swap_index = df.index[swaps]
            liq_values = []
            for r in df.loc[swaps, ["blockNumber", "logIndex"]].itertuples(index=False):
                liq_values.append(liq_map.get((int(r.blockNumber), int(r.logIndex))))
            df.loc[swap_index, "liquidityAfter_event"] = pd.Series(liq_values, index=swap_index, dtype=object)

            missing = int(df.loc[swaps, "liquidityAfter_event"].isna().sum())
            if missing:
                # Fallback: per-block fetch for blocks that still have missing swaps.
                miss_blocks = sorted(df.loc[swaps & df["liquidityAfter_event"].isna(), "blockNumber"].unique().tolist())
                for bn in miss_blocks:
                    # Reuse the already-decoded range fetcher for this single block (cheap).
                    one = fetch_swap_liquidity_map(
                        w3,
                        pool_checksum,
                        int(bn),
                        int(bn),
                        chunk_blocks=1,
                        max_chunk_blocks=int(args.rpc_max_swap_log_chunk_blocks),
                        rpc=rpc,
                        required_keys={
                            (int(r.blockNumber), int(r.logIndex))
                            for r in df.loc[
                                swaps & (df["blockNumber"] == bn) & df["liquidityAfter_event"].isna(),
                                ["blockNumber", "logIndex"],
                            ].itertuples(index=False)
                        },
                        allow_incomplete_required=True,
                    )
                    for (bb, li), v in one.items():
                        liq_map[(bb, li)] = v
                    # Re-fill missing swaps for that block using dtype=object.
                    block_mask = swaps & (df["blockNumber"] == bn) & df["liquidityAfter_event"].isna()
                    if block_mask.any():
                        idx = df.index[block_mask]
                        vals = []
                        for r in df.loc[block_mask, ["blockNumber", "logIndex"]].itertuples(index=False):
                            vals.append(liq_map.get((int(r.blockNumber), int(r.logIndex))))
                        df.loc[idx, "liquidityAfter_event"] = pd.Series(vals, index=idx, dtype=object)

            missing_after_blocks = int(df.loc[swaps, "liquidityAfter_event"].isna().sum())
            if missing_after_blocks:
                _log_status(
                    "WARN",
                    "Missing swap liquidity after eth_getLogs",
                    f"{missing_after_blocks:,} swaps; trying transaction receipts",
                )
                receipt_rows = [
                    (int(r.blockNumber), int(r.logIndex), str(r.transactionHash))
                    for r in df.loc[
                        swaps & df["liquidityAfter_event"].isna(),
                        ["blockNumber", "logIndex", "transactionHash"],
                    ].itertuples(index=False)
                ]
                receipt_map = fetch_swap_liquidity_from_receipts(
                    w3,
                    pool_checksum,
                    receipt_rows,
                    rpc=rpc,
                )
                for (bb, li), v in receipt_map.items():
                    liq_map[(bb, li)] = v
                receipt_mask = swaps & df["liquidityAfter_event"].isna()
                if receipt_mask.any():
                    idx = df.index[receipt_mask]
                    vals = []
                    for r in df.loc[receipt_mask, ["blockNumber", "logIndex"]].itertuples(index=False):
                        vals.append(liq_map.get((int(r.blockNumber), int(r.logIndex))))
                    df.loc[idx, "liquidityAfter_event"] = pd.Series(vals, index=idx, dtype=object)

            filled = int(df.loc[swaps, "liquidityAfter_event"].notna().sum())
            still_missing = int(df.loc[swaps, "liquidityAfter_event"].isna().sum())

            if still_missing:
                _log_status(
                    "WARN",
                    "Swap liquidity result",
                    f"filled {filled:,}/{n_swaps:,}; missing {still_missing:,}",
                )
                missing_sample = (
                    df.loc[swaps & df["liquidityAfter_event"].isna(), ["blockNumber", "logIndex"]]
                    .head(5)
                    .to_dict("records")
                )
                raise RuntimeError(
                    "Missing Swap.liquidity after quarantine-aware RPC retries; "
                    f"missing={still_missing}, sample={missing_sample}. "
                    "Try removing endpoints that return incomplete logs or use a reliable archive RPC."
                )
            else:
                _log_status("OK", "Swap liquidity result", f"filled {filled:,}/{n_swaps:,}")

            for row in rpc.adaptive_log_snapshot():
                q_seconds = float(row["quarantine_seconds"])
                q_label = f", quarantined {q_seconds:.0f}s" if q_seconds >= 0.5 else ""
                last = row["last_result_count"]
                last_label = f", last logs={last}" if last is not None else ""
                _log_status(
                    "INFO",
                    f"RPC workload {row['endpoint']}",
                    (
                        f"chunk={row['chunk_blocks']} blocks; "
                        f"ok={row['successes']}; fail={row['failures']}"
                        f"{last_label}{q_label}"
                    ),
                )

        # Ensure gas fields exist (left empty; enrich later via scripts/add_gas.py).
        for c in ("gasUsed", "gasPrice", "effectiveGasPrice"):
            if c not in df.columns:
                df[c] = None

        # Running state columns
        df, cur_L, cur_sqrt, cur_tick = compute_running_state(df, int(cur_L), int(cur_sqrt), int(cur_tick))

        # Schema stability + append
        df_out = ensure_schema_columns(df)
        csv_append(df_out, out_csv)

        events_written += int(len(df_out))
        last_row = df_out.iloc[-1]
        last_written_key = (int(last_row["blockNumber"]), int(last_row["logIndex"]))

        # Checkpoint update (cursor ids correspond to last *streamed* events,
        # but we only persist at flush boundaries so they are safe to resume).
        ckpt_payload = {
            "ckpt_version": 2,
            "pool": pool_lower,
            "start_ts": int(start_ts),
            "end_ts": int(end_ts),
            "graph_url": str(args.graph_url).strip(),
            "out_csv": out_csv,
            "token0_decimals": int(token0_decimals),
            "token1_decimals": int(token1_decimals),
            "cur_L": int(cur_L),
            "cur_sqrt": int(cur_sqrt),
            "cur_tick": int(cur_tick),
            "cursor": {
                "swap_last_id": str(cur_swap.last_id or ""),
                "mint_last_id": str(cur_mint.last_id or ""),
                "burn_last_id": str(cur_burn.last_id or ""),
                "swap_offset": int(cur_swap.offset or 0),
                "mint_offset": int(cur_mint.offset or 0),
                "burn_offset": int(cur_burn.offset or 0),
            },
            "events_written": int(events_written),
            "last_written": {"blockNumber": int(last_row["blockNumber"]), "logIndex": int(last_row["logIndex"])},
            "updated_at": int(time.time()),
        }
        save_checkpoint_atomic(ckpt_path, ckpt_payload)

        # Progress print
        now = time.time()
        if now - last_print > 5.0:
            elapsed = now - t0
            rate = events_written / elapsed if elapsed > 0 else 0.0
            _log_status(
                "OK",
                "CSV append",
                f"wrote {len(df_out):,} rows; total {events_written:,}; rate {rate:,.0f} rows/s",
            )
            last_print = now

        buf = []

    max_events = int(args.max_events or 0)

    try:
        _log_section("Event stream")
        _log_status("RUN", "Streaming events from subgraph")
        for etype, ev in stream:
            streamed_total += 1
            bn = int(ev["transaction"]["blockNumber"])
            li = int(ev.get("logIndex") or 0)

            # Skip anything already written (resume robustness).
            if last_written_key is not None and (bn, li) <= last_written_key:
                continue

            base = {
                "blockNumber": bn,
                "logIndex": li,
                "timestamp": int(ev["timestamp"]),
                "transactionHash": str(ev["transaction"]["id"]),
                "origin": ev.get("origin"),
                "gasUsed": None,
                "gasPrice": None,
                "effectiveGasPrice": None,
            }

            if etype == "swap":
                row = {
                    **base,
                    "eventType": "Swap",
                    "sender": ev.get("sender"),
                    "owner": None,
                    "recipient": ev.get("recipient"),
                    "amount0": ev.get("amount0"),
                    "amount1": ev.get("amount1"),
                    "sqrtPriceX96_event": int(ev["sqrtPriceX96"]),
                    "tick_event": int(ev["tick"]),
                    "liquidityAfter_event": None,  # filled via RPC logs on flush
                    "tickLower": None,
                    "tickUpper": None,
                    "liquidityDelta": None,
                }
            elif etype == "mint":
                row = {
                    **base,
                    "eventType": "Mint",
                    "sender": ev.get("sender"),
                    "owner": ev.get("owner"),
                    "recipient": None,
                    "amount0": ev.get("amount0"),
                    "amount1": ev.get("amount1"),
                    "sqrtPriceX96_event": None,
                    "tick_event": None,
                    "liquidityAfter_event": None,
                    "tickLower": int(ev["tickLower"]),
                    "tickUpper": int(ev["tickUpper"]),
                    "liquidityDelta": int(ev["amount"]),
                }
            else:  # burn
                row = {
                    **base,
                    "eventType": "Burn",
                    "sender": None,
                    "owner": ev.get("owner"),
                    "recipient": None,
                    "amount0": ev.get("amount0"),
                    "amount1": ev.get("amount1"),
                    "sqrtPriceX96_event": None,
                    "tick_event": None,
                    "liquidityAfter_event": None,
                    "tickLower": int(ev["tickLower"]),
                    "tickUpper": int(ev["tickUpper"]),
                    "liquidityDelta": -int(ev["amount"]),
                }

            buf.append(row)

            if heartbeat_s > 0:
                now = time.time()
                if now - last_heartbeat >= heartbeat_s:
                    ts = int(ev.get("timestamp") or 0)
                    ts_s = str(pd.to_datetime(ts, unit="s", utc=True)) if ts else "?"
                    _log_status(
                        "INFO",
                        "Stream heartbeat",
                        (
                            f"streamed {streamed_total:,}; buffered {len(buf):,}; "
                            f"written {events_written:,}; last {bn:,}:{li} @ {ts_s}"
                        ),
                    )
                    last_heartbeat = now

            if max_events and (events_written + len(buf)) >= max_events:
                flush_buffer()
                break

            if len(buf) >= int(args.flush_every_events):
                flush_buffer()
                if max_events and events_written >= max_events:
                    break
    finally:
        # If an exception is already propagating, do not retry the same buffered
        # flush and obscure the original failure with duplicate progress output.
        if sys.exc_info()[0] is None:
            flush_buffer()

    elapsed = time.time() - t0
    rate = events_written / elapsed if elapsed > 0 else 0.0
    _log_section("Completed")
    _log_kv("Rows written", f"{events_written:,}")
    _log_kv("Elapsed", f"{elapsed:.1f}s")
    _log_kv("Average rate", f"{rate:,.0f} rows/s")
    _log_kv("Output CSV", out_csv)


if __name__ == "__main__":
    main()
