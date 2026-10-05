"""
quarantined_rpc.py — JSON-RPC caller with endpoint quarantine (429/Retry-After aware).

Public RPC endpoints often enforce per-IP and per-key limits. When an endpoint
returns HTTP 429 with a `Retry-After` header (or similar), blindly retrying the
same endpoint wastes time and can keep you locked out for longer.

This module implements a tiny JSON-RPC client that:
  - cycles endpoints in a deterministic round-robin
  - quarantines endpoints on 429 according to `Retry-After`
  - retries on transient network/5xx errors by switching endpoint

It is intentionally lightweight and script-friendly (not a full provider
replacement).
"""

from __future__ import annotations

import datetime as _dt
import random
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests


class QuarantinedRPCError(RuntimeError):
    """Raised when a JSON-RPC call fails after exhausting attempts."""


@dataclass
class EndpointStatus:
    """Track per-endpoint quarantine state."""

    url: str
    quarantine_until: float = 0.0
    last_error: Optional[str] = None
    last_status_code: Optional[int] = None
    log_chunk_blocks: int = 1
    log_success_streak: int = 0
    log_success_count: int = 0
    log_failure_count: int = 0
    log_last_result_count: Optional[int] = None
    log_last_error: Optional[str] = None
    rate_limit_streak: int = 0
    rate_limit_count: int = 0


class QuarantinedRPC:
    """
    Call JSON-RPC methods across multiple endpoints with quarantine on 429.

    Parameters
    ----------
    urls:
        Sequence of endpoint URLs (HTTPS recommended). Empty/whitespace entries
        are ignored.
    timeout_seconds:
        Per-request timeout in seconds for HTTP requests.
    max_attempts:
        Maximum number of attempts per call. Each attempt picks a non-quarantined
        endpoint (round-robin). If all endpoints are quarantined, the caller
        will wait briefly (up to `max_wait_when_all_quarantined_seconds`) and
        then re-check.
    backoff_base_seconds:
        Base for exponential backoff between attempts on transient failures.
    max_wait_when_all_quarantined_seconds:
        If all endpoints are quarantined and the soonest release time is further
        than this threshold, raise immediately instead of sleeping for a long time.

    Returns
    -------
    QuarantinedRPC
        Instance.

    Notes
    -----
    - This client is designed to avoid hammering endpoints that explicitly ask
      us to slow down. It does not attempt to perfectly classify all provider
      error messages.
    - Determinism: endpoint selection is round-robin (not random), so behavior is
      reproducible given the same failures/quarantine timings.

    Examples
    --------
    >>> rpc = QuarantinedRPC([\"http://localhost:8545\"], max_attempts=1)
    >>> isinstance(rpc, QuarantinedRPC)
    True
    """

    def __init__(
        self,
        urls: Sequence[str],
        timeout_seconds: float = 30.0,
        max_attempts: int = 12,
        backoff_base_seconds: float = 0.6,
        max_wait_when_all_quarantined_seconds: float = 30.0,
        user_agent: str = "MEV_analysis/QuarantinedRPC",
        initial_log_chunk_blocks: int = 10,
        max_log_chunk_blocks: int = 200,
        min_log_chunk_blocks: int = 1,
        log_growth_successes: int = 6,
        log_growth_factor: float = 1.5,
        rate_limit_base_quarantine_seconds: float = 60.0,
        rate_limit_max_quarantine_seconds: float = 1800.0,
    ) -> None:
        cleaned = [str(u).strip() for u in urls if str(u).strip()]
        if not cleaned:
            raise ValueError("At least one RPC URL is required")

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})

        self._min_log_chunk_blocks = max(1, int(min_log_chunk_blocks))
        self._max_log_chunk_blocks = max(self._min_log_chunk_blocks, int(max_log_chunk_blocks))
        self._initial_log_chunk_blocks = min(
            self._max_log_chunk_blocks,
            max(self._min_log_chunk_blocks, int(initial_log_chunk_blocks)),
        )
        self._log_growth_successes = max(1, int(log_growth_successes))
        self._log_growth_factor = max(1.0, float(log_growth_factor))
        self._rate_limit_base_quarantine = max(1.0, float(rate_limit_base_quarantine_seconds))
        self._rate_limit_max_quarantine = max(
            self._rate_limit_base_quarantine,
            float(rate_limit_max_quarantine_seconds),
        )

        self._endpoints: List[EndpointStatus] = [
            EndpointStatus(url=u, log_chunk_blocks=self._initial_log_chunk_blocks)
            for u in cleaned
        ]
        self._rr_index = 0
        self._timeout_seconds = float(timeout_seconds)
        self._max_attempts = int(max_attempts)
        self._backoff_base_seconds = float(backoff_base_seconds)
        self._max_wait_all_quarantined = float(max_wait_when_all_quarantined_seconds)

        # JSON-RPC id is arbitrary; keep it incrementing for debuggability.
        self._rpc_id = random.randint(1, 1_000_000)
        self._last_wait_print = 0.0
        self._last_quarantine_print: Dict[str, float] = {}

    def _short_name(self, url: str) -> str:
        """Return a safe, non-secret endpoint identifier for logs/errors."""
        raw = str(url)
        if "://" not in raw:
            authority = raw.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
            return authority.rsplit("@", 1)[-1] or "<rpc-endpoint>"

        try:
            parsed = urlparse(raw)
            if parsed.hostname:
                host = parsed.hostname
                try:
                    port = parsed.port
                except ValueError:
                    port = None
                return f"{host}:{port}" if port is not None else host
            if parsed.netloc:
                return parsed.netloc.rsplit("@", 1)[-1] or "<rpc-endpoint>"
        except Exception:
            pass
        return "<rpc-endpoint>"

    def _redact_text(self, text: object) -> str:
        """Redact URL paths, userinfo, and common secret assignments from provider text."""
        safe = str(text)

        def _replace_url(match: re.Match[str]) -> str:
            return f"<rpc-url:{self._short_name(match.group(0))}>"

        safe = re.sub(r"https?://[^\s'\"<>),]+", _replace_url, safe)
        safe = re.sub(
            r"(?i)((?:api[_-]?key|token|secret|password|passwd)\s*[=:]\s*)([^\s,;]+)",
            r"\1<redacted>",
            safe,
        )
        return safe

    def endpoints(self) -> List[str]:
        """
        List configured endpoint URLs.

        Parameters
        ----------
        None

        Returns
        -------
        list[str]
            Endpoint URLs in the order used for round-robin selection.

        Notes
        -----
        This reflects the configuration passed at construction time.

        Examples
        --------
        >>> rpc = QuarantinedRPC([\"http://localhost:8545\"], max_attempts=1)
        >>> rpc.endpoints() == [\"http://localhost:8545\"]
        True
        """
        return [e.url for e in self._endpoints]

    def _parse_retry_after_seconds(self, retry_after: Optional[str]) -> Optional[float]:
        """Parse Retry-After header (seconds or HTTP-date)."""
        if not retry_after:
            return None
        s = str(retry_after).strip()
        if not s:
            return None
        if s.isdigit():
            return float(int(s))
        try:
            dt = parsedate_to_datetime(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_dt.timezone.utc)
            now = _dt.datetime.now(tz=_dt.timezone.utc)
            return max(0.0, (dt - now).total_seconds())
        except Exception:
            return None

    def _parse_json_rpc_body(self, idx: int, url: str, resp: requests.Response) -> Dict[str, Any]:
        """Parse and validate a JSON-RPC response body."""
        try:
            data = resp.json()
        except ValueError as exc:
            # requests raises requests.exceptions.JSONDecodeError here, which is
            # not guaranteed to be the stdlib json.JSONDecodeError class. Treat
            # truncated/malformed provider bodies as transient RPC failures.
            self._quarantine(idx, 30.0, "Malformed or non-JSON response body")
            raise QuarantinedRPCError(
                f"Malformed or non-JSON response from {self._short_name(url)}: {self._redact_text(exc)}"
            ) from exc

        if not isinstance(data, dict):
            self._quarantine(idx, 30.0, f"Malformed JSON-RPC response body: {type(data).__name__}")
            raise QuarantinedRPCError(
                f"Malformed JSON-RPC response from {self._short_name(url)}: "
                f"expected object, got {type(data).__name__}"
            )

        return data

    def _pick_endpoint(self) -> Tuple[int, EndpointStatus]:
        """Pick next non-quarantined endpoint (round-robin)."""
        now = time.time()
        n = len(self._endpoints)
        for k in range(n):
            idx = (self._rr_index + k) % n
            ep = self._endpoints[idx]
            if now >= ep.quarantine_until:
                self._rr_index = (idx + 1) % n
                return idx, ep
        # all quarantined
        soonest = min(self._endpoints, key=lambda e: e.quarantine_until)
        wait_for = max(0.0, soonest.quarantine_until - now)
        if wait_for > 0.5 and (now - self._last_wait_print) > 30.0:
            # Keep this very lightweight: one line every 30s at most.
            print(f"RPC: all endpoints quarantined; waiting {wait_for:.1f}s for the next one to reopen…", flush=True)
            self._last_wait_print = now
        if wait_for > self._max_wait_all_quarantined:
            raise QuarantinedRPCError(
                "All RPC endpoints are quarantined "
                f"(soonest release in {wait_for:.1f}s, threshold {self._max_wait_all_quarantined:.1f}s). "
                "Remove/replace the rate-limited endpoint(s) or wait and retry."
            )
        time.sleep(wait_for)
        # After sleeping, pick again (should succeed unless quarantine extended).
        return self._pick_endpoint()

    def _quarantine(self, idx: int, seconds: float, reason: str) -> None:
        ep = self._endpoints[idx]
        until = time.time() + max(0.0, float(seconds))
        ep.quarantine_until = max(ep.quarantine_until, until)
        ep.last_error = reason

    def _quarantine_rate_limited(
        self,
        idx: int,
        *,
        retry_after: Optional[float],
        reason: str,
    ) -> float:
        """
        Quarantine an endpoint after a rate limit with exponential cooldown.

        Parameters
        ----------
        idx:
            Endpoint index.
        retry_after:
            Provider-supplied Retry-After seconds, if available.
        reason:
            Human-readable reason stored in endpoint diagnostics.

        Returns
        -------
        float
            Quarantine duration in seconds.

        Notes
        -----
        Public endpoints sometimes return repeated 429s without a Retry-After
        header. A fixed 60s cooldown can cause noisy retry loops. The cooldown
        doubles on consecutive rate-limit failures for that endpoint and resets
        after a successful request.
        """
        ep = self._endpoints[int(idx)]
        ep.rate_limit_streak += 1
        ep.rate_limit_count += 1
        exponential = self._rate_limit_base_quarantine * (2 ** max(0, ep.rate_limit_streak - 1))
        requested = float(retry_after) if retry_after is not None else 0.0
        quarantine_for = min(self._rate_limit_max_quarantine, max(requested, exponential))
        self._quarantine(idx, quarantine_for, reason)
        return quarantine_for

    def configure_log_workload(
        self,
        *,
        initial_chunk_blocks: Optional[int] = None,
        max_chunk_blocks: Optional[int] = None,
        reset: bool = False,
    ) -> None:
        """
        Configure per-endpoint adaptive `eth_getLogs` workload limits.

        Parameters
        ----------
        initial_chunk_blocks:
            Optional initial block span assigned to endpoints that have not yet
            learned a different span.
        max_chunk_blocks:
            Optional maximum block span an endpoint may grow to.
        reset:
            If True, reset every endpoint to the initial span and clear adaptive
            success/failure counters.

        Returns
        -------
        None

        Notes
        -----
        This method does not change quarantine state. It is safe to call at the
        beginning of a fetch to synchronize CLI limits without discarding useful
        learning across flushes.
        """
        if max_chunk_blocks is not None:
            self._max_log_chunk_blocks = max(self._min_log_chunk_blocks, int(max_chunk_blocks))
        if initial_chunk_blocks is not None:
            self._initial_log_chunk_blocks = min(
                self._max_log_chunk_blocks,
                max(self._min_log_chunk_blocks, int(initial_chunk_blocks)),
            )
        for ep in self._endpoints:
            if reset or ep.log_chunk_blocks < self._min_log_chunk_blocks:
                ep.log_chunk_blocks = self._initial_log_chunk_blocks
            ep.log_chunk_blocks = min(self._max_log_chunk_blocks, max(self._min_log_chunk_blocks, ep.log_chunk_blocks))
            if reset:
                ep.log_success_streak = 0
                ep.log_success_count = 0
                ep.log_failure_count = 0
                ep.log_last_result_count = None
                ep.log_last_error = None

    def pick_endpoint_for_log_range(self) -> Tuple[int, str, int]:
        """
        Pick the next available endpoint and return its current log chunk size.

        Parameters
        ----------
        None

        Returns
        -------
        tuple[int, str, int]
            Endpoint index, endpoint URL, and current adaptive block span.

        Notes
        -----
        Endpoint selection reuses the quarantine-aware round-robin picker. If
        every endpoint is quarantined, this method waits or raises according to
        the existing quarantine policy.
        """
        idx, ep = self._pick_endpoint()
        chunk = min(self._max_log_chunk_blocks, max(self._min_log_chunk_blocks, int(ep.log_chunk_blocks)))
        return idx, ep.url, chunk

    def endpoint_short_name(self, idx: int) -> str:
        """
        Return a non-secret display name for an endpoint index.

        Parameters
        ----------
        idx:
            Endpoint index returned by `pick_endpoint_for_log_range`.

        Returns
        -------
        str
            Hostname or safe fallback label.
        """
        return self._short_name(self._endpoints[int(idx)].url)

    def note_log_success(self, idx: int, *, result_count: int, soft_log_limit: int) -> None:
        """
        Record a successful adaptive `eth_getLogs` request.

        Parameters
        ----------
        idx:
            Endpoint index.
        result_count:
            Number of logs returned by the request.
        soft_log_limit:
            Soft result limit used by the caller.

        Returns
        -------
        None

        Notes
        -----
        After several low-pressure successes, the endpoint's block span grows by
        `log_growth_factor`, capped by `max_log_chunk_blocks`.
        """
        ep = self._endpoints[int(idx)]
        ep.log_success_count += 1
        ep.log_success_streak += 1
        ep.rate_limit_streak = 0
        ep.log_last_result_count = int(result_count)
        ep.log_last_error = None
        pressure_threshold = 0.70 * max(1, int(soft_log_limit))
        if int(result_count) <= pressure_threshold and ep.log_success_streak >= self._log_growth_successes:
            old = max(self._min_log_chunk_blocks, int(ep.log_chunk_blocks))
            grown = int(max(old + 1, round(old * self._log_growth_factor)))
            ep.log_chunk_blocks = min(self._max_log_chunk_blocks, grown)
            ep.log_success_streak = 0

    def note_log_failure(self, idx: int, reason: str) -> None:
        """
        Record a failed adaptive `eth_getLogs` request and shrink its span.

        Parameters
        ----------
        idx:
            Endpoint index.
        reason:
            Short failure reason for diagnostics.

        Returns
        -------
        None

        Notes
        -----
        Only the failing endpoint is penalized. Other endpoints keep their
        learned chunk sizes.
        """
        ep = self._endpoints[int(idx)]
        old = max(self._min_log_chunk_blocks, int(ep.log_chunk_blocks))
        ep.log_chunk_blocks = max(self._min_log_chunk_blocks, old // 2)
        ep.log_success_streak = 0
        ep.log_failure_count += 1
        ep.log_last_error = str(reason)

    def adaptive_log_snapshot(self) -> List[Dict[str, Any]]:
        """
        Return a diagnostic snapshot of adaptive log workload state.

        Parameters
        ----------
        None

        Returns
        -------
        list[dict[str, object]]
            One row per endpoint with hostname, chunk size, counters, last
            result/error, and remaining quarantine seconds.
        """
        now = time.time()
        rows: List[Dict[str, Any]] = []
        for ep in self._endpoints:
            rows.append(
                {
                    "endpoint": self._short_name(ep.url),
                    "chunk_blocks": int(ep.log_chunk_blocks),
                    "successes": int(ep.log_success_count),
                    "failures": int(ep.log_failure_count),
                    "last_result_count": ep.log_last_result_count,
                    "last_error": ep.log_last_error,
                    "quarantine_seconds": max(0.0, float(ep.quarantine_until - now)),
                    "rate_limit_count": int(ep.rate_limit_count),
                    "rate_limit_streak": int(ep.rate_limit_streak),
                }
            )
        return rows

    def call_endpoint_once(self, idx: int, method: str, params: List[Any]) -> Any:
        """
        Call one selected endpoint exactly once.

        Parameters
        ----------
        idx:
            Endpoint index returned by `pick_endpoint_for_log_range`.
        method:
            JSON-RPC method name.
        params:
            JSON-RPC params list.

        Returns
        -------
        Any
            JSON-RPC `result`.

        Notes
        -----
        This is used by adaptive schedulers that need to update the selected
        endpoint's workload based on the outcome. It preserves quarantine
        behavior for HTTP 429, transient HTTP failures, malformed responses, and
        provider-side rate-limit messages, but it does not retry internally.
        """
        if not isinstance(params, list):
            raise TypeError("params must be a list")

        ep = self._endpoints[int(idx)]
        url = ep.url
        display_url = self._short_name(url)
        self._rpc_id += 1
        payload = {"jsonrpc": "2.0", "id": self._rpc_id, "method": method, "params": params}

        try:
            resp = self._session.post(url, json=payload, timeout=self._timeout_seconds)
            ep.last_status_code = int(resp.status_code)

            if resp.status_code == 429:
                retry_after = self._parse_retry_after_seconds(resp.headers.get("Retry-After"))
                quarantine_for = self._quarantine_rate_limited(
                    idx,
                    retry_after=retry_after,
                    reason=f"HTTP 429 Retry-After={resp.headers.get('Retry-After')!r}",
                )
                self._print_quarantine(url, quarantine_for, f"HTTP 429, Retry-After={resp.headers.get('Retry-After')!r}")
                raise QuarantinedRPCError(f"HTTP 429 from {display_url}")

            if 500 <= resp.status_code < 600:
                self._quarantine(idx, 10.0, f"HTTP {resp.status_code}")
                raise QuarantinedRPCError(f"HTTP {resp.status_code} from {display_url}")

            resp.raise_for_status()

            data = self._parse_json_rpc_body(idx, url, resp)

            if "error" in data and data["error"] is not None:
                err = data["error"]
                if isinstance(err, dict):
                    code = err.get("code")
                    msg = str(err.get("message", ""))
                else:
                    code = None
                    msg = str(err)
                safe_msg = self._redact_text(msg)
                msg_l = msg.lower()
                if ("rate limit" in msg_l) or ("too many request" in msg_l) or (code in (-32090,)):
                    self._quarantine_rate_limited(
                        idx,
                        retry_after=None,
                        reason=f"JSON-RPC rate limit: {code} {safe_msg}",
                    )
                elif any(s in msg_l for s in ("upstream", "gateway", "temporarily unavailable", "connection")):
                    self._quarantine(idx, 10.0, f"JSON-RPC transient error: {code} {safe_msg}")
                raise QuarantinedRPCError(f"JSON-RPC error from {display_url}: {code} {safe_msg}")

            if "result" not in data:
                self._quarantine(idx, 30.0, "Malformed JSON-RPC response body: missing result")
                raise QuarantinedRPCError(f"Malformed JSON-RPC response from {display_url}: missing 'result'")

            return data["result"]

        except (requests.Timeout, requests.ConnectionError) as exc:
            self._quarantine(idx, 10.0, exc.__class__.__name__)
            raise QuarantinedRPCError(f"{exc.__class__.__name__} from {display_url}") from None
        except requests.HTTPError as exc:
            self._quarantine(idx, 30.0, f"HTTPError {getattr(exc.response, 'status_code', None)}")
            raise QuarantinedRPCError(f"HTTPError from {display_url}: status={getattr(exc.response, 'status_code', None)}") from None

    def _print_quarantine(self, url: str, seconds: float, reason: str) -> None:
        short = self._short_name(url)
        now = time.time()
        last = self._last_quarantine_print.get(short, 0.0)
        if seconds >= 5.0 and (now - last) > 15.0:
            print(f"  [WARN] RPC quarantine  {short} for {seconds:.0f}s ({reason})", flush=True)
            self._last_quarantine_print[short] = now

    def call(self, method: str, params: List[Any]) -> Any:
        """
        Call a JSON-RPC method with endpoint quarantine on 429.

        Parameters
        ----------
        method:
            JSON-RPC method name (e.g., \"eth_getLogs\").
        params:
            JSON-RPC params list.

        Returns
        -------
        Any
            The `result` field from the JSON-RPC response.

        Notes
        -----
        - On HTTP 429, quarantines the endpoint for `Retry-After` seconds when present;
          otherwise uses a conservative default (60s).
        - On transient network errors (timeouts, connection errors) and HTTP 5xx,
          quarantines the endpoint briefly and tries another.
        - If the server returns a JSON-RPC `error` payload, this raises `QuarantinedRPCError`
          (caller decides whether to split ranges, etc.).

        Examples
        --------
        >>> rpc = QuarantinedRPC([\"http://localhost:8545\"], max_attempts=1)
        >>> isinstance(rpc.call, object)
        True
        """
        if not isinstance(params, list):
            raise TypeError("params must be a list")

        last_exc: Optional[Exception] = None
        current_sleep = self._backoff_base_seconds

        for attempt in range(self._max_attempts):
            idx, ep = self._pick_endpoint()
            url = ep.url
            display_url = self._short_name(url)

            self._rpc_id += 1
            payload = {"jsonrpc": "2.0", "id": self._rpc_id, "method": method, "params": params}

            try:
                resp = self._session.post(url, json=payload, timeout=self._timeout_seconds)
                ep.last_status_code = int(resp.status_code)

                # HTTP-level rate limit / bans
                if resp.status_code == 429:
                    retry_after = self._parse_retry_after_seconds(resp.headers.get("Retry-After"))
                    quarantine_for = self._quarantine_rate_limited(
                        idx,
                        retry_after=retry_after,
                        reason=f"HTTP 429 Retry-After={resp.headers.get('Retry-After')!r}",
                    )
                    self._print_quarantine(url, quarantine_for, f"HTTP 429, Retry-After={resp.headers.get('Retry-After')!r}")
                    last_exc = QuarantinedRPCError(f"HTTP 429 from {display_url}")
                    time.sleep(current_sleep)
                    current_sleep *= 1.25
                    continue

                # Retry on transient 5xx
                if 500 <= resp.status_code < 600:
                    self._quarantine(idx, 10.0, f"HTTP {resp.status_code}")
                    last_exc = QuarantinedRPCError(f"HTTP {resp.status_code} from {display_url}")
                    time.sleep(current_sleep)
                    current_sleep *= 1.25
                    continue

                resp.raise_for_status()

                try:
                    data = self._parse_json_rpc_body(idx, url, resp)
                except QuarantinedRPCError as exc:
                    last_exc = exc
                    time.sleep(current_sleep)
                    current_sleep *= 1.25
                    continue

                if "error" in data and data["error"] is not None:
                    err = data["error"]
                    if isinstance(err, dict):
                        code = err.get("code")
                        msg = str(err.get("message", ""))
                    else:
                        code = None
                        msg = str(err)
                    safe_msg = self._redact_text(msg)
                    msg_l = msg.lower()
                    # Rate limit reported as JSON-RPC error payload (provider-specific).
                    if ("rate limit" in msg_l) or ("too many request" in msg_l) or (code in (-32090,)):
                        self._quarantine_rate_limited(
                            idx,
                            retry_after=None,
                            reason=f"JSON-RPC rate limit: {code} {safe_msg}",
                        )
                        last_exc = QuarantinedRPCError(f"JSON-RPC rate limit from {display_url}: {code} {safe_msg}")
                        time.sleep(current_sleep)
                        current_sleep *= 1.25
                        continue
                    raise QuarantinedRPCError(f"JSON-RPC error from {display_url}: {code} {safe_msg}")

                if "result" not in data:
                    self._quarantine(idx, 30.0, "Malformed JSON-RPC response body: missing result")
                    raise QuarantinedRPCError(f"Malformed JSON-RPC response from {display_url}: missing 'result'")

                ep.rate_limit_streak = 0
                return data["result"]

            except (requests.Timeout, requests.ConnectionError) as exc:
                self._quarantine(idx, 10.0, exc.__class__.__name__)
                last_exc = QuarantinedRPCError(f"{exc.__class__.__name__} from {display_url}")
                time.sleep(current_sleep)
                current_sleep *= 1.25
                continue
            except requests.HTTPError as exc:
                # Any other 4xx: quarantine briefly and try other endpoint.
                self._quarantine(idx, 30.0, f"HTTPError {getattr(exc.response, 'status_code', None)}")
                last_exc = QuarantinedRPCError(
                    f"HTTPError from {display_url}: status={getattr(exc.response, 'status_code', None)}"
                )
                time.sleep(current_sleep)
                current_sleep *= 1.25
                continue

        raise QuarantinedRPCError(f"JSON-RPC call failed after {self._max_attempts} attempts: {last_exc}")
