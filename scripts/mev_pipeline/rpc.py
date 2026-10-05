"""
Shared RPC and checkpoint helpers for incremental enrichment scripts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence


DEFAULT_RPC_URLS: Sequence[str] = (
    "https://eth.llamarpc.com",
    "https://cloudflare-eth.com",
    "https://ethereum.publicnode.com",
    "https://eth.drpc.org",
    "https://1rpc.io/eth",
    "https://rpc.ankr.com/eth",
    "https://rpc.flashbots.net/fast",
)


def build_mainnet_rpc_line(urls: Sequence[str], *, timeout: float = 5.0) -> str:
    """
    Filter candidate RPC URLs to Ethereum mainnet endpoints.

    Parameters
    ----------
    urls:
        Candidate HTTP RPC URLs.
    timeout:
        Per-endpoint timeout for reachability checks.

    Returns
    -------
    str
        Space-separated list of reachable Ethereum mainnet endpoints.

    Notes
    -----
    The function probes `eth_chainId` and raises if none of the provided
    endpoints are usable.

    Examples
    --------
    >>> isinstance(DEFAULT_RPC_URLS, tuple)
    True
    """
    from web3 import Web3

    ok_urls = []
    for url in urls:
        try:
            web3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": timeout}))
            if web3.eth.chain_id == 1:
                ok_urls.append(url)
        except Exception:
            continue
    if not ok_urls:
        raise RuntimeError("No Ethereum mainnet endpoints are reachable.")
    return " ".join(ok_urls)


def create_mainnet_web3(
    *,
    env: Optional[Mapping[str, str]] = None,
    default_urls: Sequence[str] = DEFAULT_RPC_URLS,
    request_timeout: float = 30.0,
):
    """
    Create a multi-endpoint Web3 provider configured for Ethereum mainnet.

    Parameters
    ----------
    env:
        Optional environment mapping. Defaults to `os.environ`.
    default_urls:
        Candidate fallback RPC URLs probed when no environment variable is set.
    request_timeout:
        Timeout used for Web3 requests.

    Returns
    -------
    web3.Web3
        Mainnet-connected Web3 instance with multi-provider failover.

    Notes
    -----
    The environment variables `MEV_RPC_URLS` and `WEB3_PROVIDER_URI` are checked
    first. If neither is set, the function probes `default_urls`.

    Examples
    --------
    >>> callable(create_mainnet_web3)
    True
    """
    from eth_defi.provider.multi_provider import create_multi_provider_web3

    env_map = dict(os.environ if env is None else env)
    rpc_line = env_map.get("MEV_RPC_URLS") or env_map.get("WEB3_PROVIDER_URI")
    if rpc_line and rpc_line.strip():
        web3 = create_multi_provider_web3(rpc_line.strip(), request_kwargs={"timeout": request_timeout})
    else:
        rpc_line = build_mainnet_rpc_line(default_urls)
        web3 = create_multi_provider_web3(rpc_line, request_kwargs={"timeout": request_timeout})

    if web3.eth.chain_id != 1:
        raise RuntimeError(f"Connected chain is not Ethereum mainnet (chain_id={web3.eth.chain_id}).")
    return web3


def load_json_checkpoint(path: Path, *, defaults: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    Load a JSON checkpoint with backward-compatible defaults.

    Parameters
    ----------
    path:
        Checkpoint file path.
    defaults:
        Optional default payload merged into the loaded JSON object.

    Returns
    -------
    dict[str, Any]
        Parsed checkpoint payload.

    Notes
    -----
    Invalid or missing checkpoint files return a copy of `defaults`.

    Examples
    --------
    >>> load_json_checkpoint(Path('/tmp/does-not-exist.json'), defaults={'a': 1})['a']
    1
    """
    payload: Dict[str, Any] = dict(defaults or {})
    if not path.exists():
        return payload
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        loaded = {}
    if isinstance(loaded, dict):
        payload.update(loaded)
    return payload


def save_json_checkpoint(path: Path, payload: MutableMapping[str, Any]) -> None:
    """
    Persist a JSON checkpoint atomically enough for script-style resumability.

    Parameters
    ----------
    path:
        Where to write the checkpoint.
    payload:
        Mapping serialized to JSON.

    Returns
    -------
    None

    Notes
    -----
    The parent directory is created automatically. This helper is intentionally
    lightweight because the repo already has a stronger atomic saver for the
    main event harvester.

    Examples
    --------
    >>> callable(save_json_checkpoint)
    True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload)), encoding="utf-8")
