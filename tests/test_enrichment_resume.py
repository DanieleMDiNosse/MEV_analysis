from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

import add_gas
import add_origin


def test_add_gas_disk_guard_allows_large_external_volume_below_ratio(monkeypatch, tmp_path):
    gib = 1024 ** 3
    monkeypatch.setattr(
        add_gas.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(total=932 * gib, free=144 * gib),
    )

    add_gas._check_disk_space_for_path(str(tmp_path / "out.csv"))


def test_add_gas_disk_guard_rejects_low_ratio_and_low_absolute_free(monkeypatch, tmp_path):
    gib = 1024 ** 3
    monkeypatch.setattr(
        add_gas.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(total=100 * gib, free=2 * gib),
    )

    try:
        add_gas._check_disk_space_for_path(str(tmp_path / "out.csv"))
    except SystemExit as exc:
        assert exc.code == 3
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("expected low-disk guard to abort")


def test_add_origin_resume_processes_all_checkpoint_pending_hashes(tmp_path, monkeypatch):
    output_csv = tmp_path / "events_with_origin.csv"
    input_csv = tmp_path / "events.csv"
    checkpoint_path = tmp_path / "origin_checkpoint.json"

    pd.DataFrame(
        {
            "transactionHash": ["0xalready", "0xpending1", "0xpending2"],
            "origin": ["0xknown", None, None],
        }
    ).to_csv(output_csv, index=False)
    input_csv.write_text("transactionHash\n0xunused\n", encoding="utf-8")
    checkpoint_path.write_text(
        json.dumps(
            {
                "processed_tx_count": 2,
                "pending_tx_hashes": ["0xpending1", "0xpending2"],
                "tx_cache": {},
            }
        ),
        encoding="utf-8",
    )

    fetched_hashes: list[str] = []

    def fake_batch_fetch_origins(w3, tx_hashes, tx_cache, *, max_workers):
        fetched_hashes.extend(tx_hashes)
        return {tx_hash: f"0xorigin{tx_hash[-1]}" for tx_hash in tx_hashes}

    monkeypatch.setattr(add_origin, "_get_web3", lambda: object())
    monkeypatch.setattr(add_origin, "_batch_fetch_origins", fake_batch_fetch_origins)
    monkeypatch.setattr(
        add_origin,
        "_parse_args",
        lambda: SimpleNamespace(
            in_path=str(input_csv),
            out_path=str(output_csv),
            checkpoint=str(checkpoint_path),
            batch_size=10,
            workers=1,
            save_every=100,
        ),
    )

    add_origin.main()

    enriched = pd.read_csv(output_csv).set_index("transactionHash")
    assert fetched_hashes == ["0xpending1", "0xpending2"]
    assert enriched.loc["0xpending1", "origin"] == "0xorigin1"
    assert enriched.loc["0xpending2", "origin"] == "0xorigin2"
    assert not checkpoint_path.exists()


def test_add_gas_resume_processes_all_checkpoint_pending_hashes(tmp_path, monkeypatch):
    output_csv = tmp_path / "events_with_gas.csv"
    input_csv = tmp_path / "events.csv"
    checkpoint_path = tmp_path / "gas_checkpoint.json"

    pd.DataFrame(
        {
            "transactionHash": ["0xalready", "0xgas1", "0xgas2"],
            "gasUsed": [21_000, None, None],
            "gasPrice": [100, None, None],
            "effectiveGasPrice": [110, None, None],
        }
    ).to_csv(output_csv, index=False)
    input_csv.write_text("transactionHash\n0xunused\n", encoding="utf-8")
    checkpoint_path.write_text(
        json.dumps(
            {
                "processed_tx_count": 2,
                "pending_tx_hashes": ["0xgas1", "0xgas2"],
                "tx_cache": {},
            }
        ),
        encoding="utf-8",
    )

    fetched_hashes: list[str] = []

    def fake_batch_fetch_gas(tx_hashes, workers):
        fetched_hashes.extend(tx_hashes)
        return {
            tx_hash: {
                "gasUsed": 30_000 + int(tx_hash[-1]),
                "gasPrice": 200 + int(tx_hash[-1]),
                "effectiveGasPrice": 300 + int(tx_hash[-1]),
            }
            for tx_hash in tx_hashes
        }

    monkeypatch.setattr(add_gas, "get_web3", lambda: object())
    monkeypatch.setattr(add_gas, "batch_fetch_gas", fake_batch_fetch_gas)
    monkeypatch.setattr(add_gas, "_check_disk_space_for_path", lambda path: None)
    monkeypatch.setattr(
        add_gas,
        "parse_args",
        lambda: SimpleNamespace(
            input_csv=str(input_csv),
            output_csv=str(output_csv),
            checkpoint=str(checkpoint_path),
            batch_size=10,
            workers=1,
            save_every=100,
        ),
    )

    add_gas.main()

    enriched = pd.read_csv(output_csv).set_index("transactionHash")
    assert fetched_hashes == ["0xgas1", "0xgas2"]
    assert int(enriched.loc["0xgas1", "gasUsed"]) == 30_001
    assert int(enriched.loc["0xgas2", "effectiveGasPrice"]) == 302
    assert not checkpoint_path.exists()
