from __future__ import annotations

from typing import Any

import pytest
import requests

import univ3_subgraph_client as sg
from univ3_subgraph_client import SubgraphClient


class FakeGraphResponse:
    """Minimal response object for mocked subgraph HTTP calls."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = int(status_code)
        self.headers = dict(headers or {})

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err


def test_subgraph_client_respects_retry_after_header(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        FakeGraphResponse({}, status_code=429, headers={"Retry-After": "7"}),
        FakeGraphResponse({"data": {"ok": True}}),
    ]
    sleeps: list[float] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeGraphResponse:
        return responses.pop(0)

    monkeypatch.setattr(sg.requests, "post", fake_post)
    monkeypatch.setattr(sg.random, "uniform", lambda _lo, _hi: 0.0)
    monkeypatch.setattr(sg.time, "sleep", sleeps.append)

    client = SubgraphClient(
        "https://subgraph.example",
        max_retries=2,
        backoff_base=0.8,
        backoff_cap=30.0,
    )

    assert client.post("query { ok }", {}) == {"ok": True}
    assert sleeps == [7.0]


def test_subgraph_client_caps_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        FakeGraphResponse({}, status_code=500),
        FakeGraphResponse({}, status_code=500),
        FakeGraphResponse({"data": {"ok": True}}),
    ]
    sleeps: list[float] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeGraphResponse:
        return responses.pop(0)

    monkeypatch.setattr(sg.requests, "post", fake_post)
    monkeypatch.setattr(sg.random, "uniform", lambda _lo, _hi: 0.0)
    monkeypatch.setattr(sg.time, "sleep", sleeps.append)

    client = SubgraphClient(
        "https://subgraph.example",
        max_retries=3,
        backoff_base=1.0,
        backoff_cap=1.5,
    )

    assert client.post("query { ok }", {}) == {"ok": True}
    assert sleeps == [1.0, 1.5]


def test_subgraph_client_does_not_retry_non_rate_limited_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> FakeGraphResponse:
        return FakeGraphResponse({}, status_code=401)

    monkeypatch.setattr(sg.requests, "post", fake_post)
    monkeypatch.setattr(sg.time, "sleep", sleeps.append)

    client = SubgraphClient("https://subgraph.example", max_retries=3)

    with pytest.raises(requests.HTTPError):
        client.post("query { ok }", {})

    assert sleeps == []
