from __future__ import annotations

from typing import Any, Dict, List, Sequence

from univ3_subgraph_client import Cursor, merged_event_stream


def _swap(entity_id: str, timestamp: int, block_number: int, log_index: int) -> Dict[str, Any]:
    return {
        "id": entity_id,
        "timestamp": str(timestamp),
        "logIndex": str(log_index),
        "origin": "0xorigin",
        "transaction": {"id": f"0xtx{entity_id}", "blockNumber": str(block_number)},
        "sender": "0xsender",
        "recipient": "0xrecipient",
        "amount0": "1",
        "amount1": "-1",
        "sqrtPriceX96": "1",
        "tick": "0",
    }


class FakeSubgraphClient:
    """
    Minimal subgraph fake that reproduces Graph pagination semantics.

    Parameters
    ----------
    swaps:
        Swap entities available to the fake subgraph.
    mints:
        Mint entities available to the fake subgraph.
    burns:
        Burn entities available to the fake subgraph.

    Returns
    -------
    FakeSubgraphClient
        Client with a `post` method compatible with `merged_event_stream`.

    Notes
    -----
    The fake supports both the fixed `skip` cursor and the old `id_gt` cursor.
    With timestamp-ordered non-monotone ids, the old `id_gt` path drops later
    rows after the first high-id page.
    """

    def __init__(
        self,
        swaps: Sequence[Dict[str, Any]],
        mints: Sequence[Dict[str, Any]] | None = None,
        burns: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        self.entities = {
            "swaps": list(swaps),
            "mints": list(mints or []),
            "burns": list(burns or []),
        }
        self.variables_by_entity: Dict[str, List[Dict[str, Any]]] = {
            "swaps": [],
            "mints": [],
            "burns": [],
        }

    def post(self, query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        """
        Return one fake GraphQL page.

        Parameters
        ----------
        query:
            GraphQL query string. The entity collection name is inferred from it.
        variables:
            Query variables. Supports either `skip` or the legacy `afterId`.

        Returns
        -------
        dict
            GraphQL-like data payload containing one entity collection.

        Notes
        -----
        Rows are ordered by `timestamp`, matching the production query. If
        `afterId` is supplied, it is applied independently from that ordering,
        which is the unsafe behavior covered by the regression fixture.
        """
        entity_name = self._entity_name(query)
        self.variables_by_entity[entity_name].append(dict(variables))

        lo_ts = int(variables["lo"])
        hi_ts = int(variables["hi"])
        rows = [
            row
            for row in self.entities[entity_name]
            if lo_ts <= int(row["timestamp"]) <= hi_ts
        ]
        rows.sort(key=lambda row: (int(row["timestamp"]), str(row["id"])))

        if "skip" in variables:
            rows = rows[int(variables["skip"]):]
        elif variables.get("afterId"):
            # This branch models the old bug: `id_gt` filters by id even though
            # the page order is timestamp-based.
            after_id = str(variables["afterId"])
            rows = [row for row in rows if str(row["id"]) > after_id]

        return {entity_name: rows[: int(variables["n"])]}

    @staticmethod
    def _entity_name(query: str) -> str:
        if "swaps(" in query:
            return "swaps"
        if "mints(" in query:
            return "mints"
        if "burns(" in query:
            return "burns"
        raise AssertionError(f"Unexpected query: {query}")


def test_merged_event_stream_keeps_non_monotone_id_pages() -> None:
    swaps = [
        _swap("c", timestamp=10, block_number=100, log_index=0),
        _swap("a", timestamp=20, block_number=101, log_index=0),
        _swap("b", timestamp=30, block_number=102, log_index=0),
    ]
    client = FakeSubgraphClient(swaps)

    events = list(
        merged_event_stream(
            client,
            pool="0xpool",
            lo_ts=0,
            hi_ts=100,
            page_size=1,
            cur_swap=Cursor(),
            cur_mint=Cursor(),
            cur_burn=Cursor(),
        )
    )

    assert [(etype, event["id"]) for etype, event in events] == [
        ("swap", "c"),
        ("swap", "a"),
        ("swap", "b"),
    ]
    assert [variables["skip"] for variables in client.variables_by_entity["swaps"]] == [0, 1, 2, 3]
    assert all("afterId" not in variables for variables in client.variables_by_entity["swaps"])


def test_merged_event_stream_resumes_after_last_id_without_id_gt_filter() -> None:
    swaps = [
        _swap("c", timestamp=10, block_number=100, log_index=0),
        _swap("a", timestamp=20, block_number=101, log_index=0),
        _swap("b", timestamp=30, block_number=102, log_index=0),
    ]
    client = FakeSubgraphClient(swaps)

    events = list(
        merged_event_stream(
            client,
            pool="0xpool",
            lo_ts=0,
            hi_ts=100,
            page_size=1,
            cur_swap=Cursor(last_id="c"),
            cur_mint=Cursor(),
            cur_burn=Cursor(),
        )
    )

    assert [(etype, event["id"]) for etype, event in events] == [
        ("swap", "a"),
        ("swap", "b"),
    ]


def test_merged_event_stream_resumes_from_stable_offset_without_scan() -> None:
    swaps = [
        _swap("c", timestamp=10, block_number=100, log_index=0),
        _swap("a", timestamp=20, block_number=101, log_index=0),
        _swap("b", timestamp=30, block_number=102, log_index=0),
    ]
    client = FakeSubgraphClient(swaps)

    events = list(
        merged_event_stream(
            client,
            pool="0xpool",
            lo_ts=0,
            hi_ts=100,
            page_size=1,
            cur_swap=Cursor(last_id="c", offset=1),
            cur_mint=Cursor(),
            cur_burn=Cursor(),
        )
    )

    assert [(etype, event["id"]) for etype, event in events] == [
        ("swap", "a"),
        ("swap", "b"),
    ]
    assert client.variables_by_entity["swaps"][0]["skip"] == 1
