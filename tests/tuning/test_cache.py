"""Tests for the schema-versioned tuning cache and canonical cache keys."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gallop.tuning import (
    TUNING_CACHE_SCHEMA_VERSION,
    TuningCache,
    cache_key_for,
    payload_fingerprint,
)
from gallop.tuning import cache as cache_module


def _write_raw_entry(cache: TuningCache, key: str, text: str) -> None:
    """Write raw JSON text to one cache entry path for corruption tests."""
    cache.root.mkdir(parents=True, exist_ok=True)
    (cache.root / f"{key}.json").write_text(text, encoding="utf-8")


def _write_raw_envelope(cache: TuningCache, key: str, envelope: dict[str, Any]) -> None:
    """Write a JSON envelope object to one cache entry path."""
    _write_raw_entry(cache, key, json.dumps(envelope))


def test_cache_key_is_deterministic_and_order_independent() -> None:
    """Canonical cache keys match fingerprint output and ignore insertion order."""
    payload = {"runtime": {"triton": "3.3", "torch": "2.7.1"}, "gpu": "RTX 2060"}
    reordered = {"gpu": "RTX 2060", "runtime": {"torch": "2.7.1", "triton": "3.3"}}
    key = cache_key_for(payload)
    assert key == cache_key_for(reordered)
    assert key == payload_fingerprint(payload)
    assert len(key) == 64
    assert key != cache_key_for({**payload, "gpu": "RTX 3090"})


def test_cache_write_and_read_round_trip(tmp_path: Path) -> None:
    """A written entry is stored under the caller-supplied directory and read back."""
    root = tmp_path / "workspace" / "tuning"
    cache = TuningCache(root)
    key = cache_key_for({"structure": "Famotidine", "particles": 20000})
    payload = {
        "selected_particles": 20000,
        "measurements": [{"candidate": 20000, "throughput": 3080.0}],
        "labels": ["café", "probe"],
    }
    entry = cache.write(key, payload, created_at=1234.5)
    assert cache.root == root
    assert entry.key == key
    assert entry.schema_version == TUNING_CACHE_SCHEMA_VERSION
    assert entry.created_at == 1234.5
    assert entry.payload == payload
    entry_path = root / f"{key}.json"
    assert entry_path.is_file()
    raw = json.loads(entry_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == TUNING_CACHE_SCHEMA_VERSION
    assert raw["key"] == key
    assert raw["payload"] == payload
    loaded = cache.read(key)
    assert loaded == entry


def test_cache_missing_entry_and_delete_report_presence(tmp_path: Path) -> None:
    """Missing entries read as None and delete reports whether a file was removed."""
    cache = TuningCache(tmp_path / "tuning")
    key = cache_key_for({"candidate": 10000})
    assert cache.read(key) is None
    assert cache.delete(key) is False
    cache.write(key, {"throughput": 2500.0})
    assert cache.read(key) is not None
    assert cache.delete(key) is True
    assert cache.read(key) is None
    assert cache.delete(key) is False


def test_cache_key_change_invalidates_previous_configuration(tmp_path: Path) -> None:
    """Changing structure or settings changes the key and misses the old entry."""
    cache = TuningCache(tmp_path / "tuning")
    old_payload = {"structure": "Famotidine", "settings": {"loss": "sum"}}
    new_payload = {"structure": "Famotidine", "settings": {"loss": "sse"}}
    old_key = cache_key_for(old_payload)
    new_key = cache_key_for(new_payload)
    cache.write(old_key, {"selected_particles": 10000})
    assert old_key != new_key
    assert cache.read(old_key) is not None
    assert cache.read(new_key) is None


def test_cache_corrupt_json_is_a_clean_miss(tmp_path: Path) -> None:
    """Malformed JSON or a non-object top-level value reads as None."""
    cache = TuningCache(tmp_path / "tuning")
    key = cache_key_for({"corrupt": True})
    _write_raw_entry(cache, key, "{not valid json")
    assert cache.read(key) is None
    _write_raw_entry(cache, key, "[1, 2, 3]")
    assert cache.read(key) is None


def test_cache_rejects_old_schema_and_invalid_envelopes(tmp_path: Path) -> None:
    """Old schemas, key mismatches and malformed fields are treated as misses."""
    cache = TuningCache(tmp_path / "tuning")
    key = cache_key_for({"entry": "base"})
    other_key = cache_key_for({"entry": "other"})
    base: dict[str, Any] = {
        "schema_version": TUNING_CACHE_SCHEMA_VERSION,
        "key": key,
        "created_at": 10.0,
        "payload": {"value": 1},
    }
    _write_raw_envelope(cache, key, base)
    assert cache.read(key) is not None
    invalid_envelopes: list[dict[str, Any]] = [
        {**base, "schema_version": TUNING_CACHE_SCHEMA_VERSION - 1},
        {**base, "schema_version": TUNING_CACHE_SCHEMA_VERSION + 1},
        {**base, "schema_version": "1"},
        {**base, "key": other_key},
        {**base, "created_at": -1.0},
        {**base, "created_at": "yesterday"},
        {**base, "payload": [1, 2, 3]},
    ]
    for envelope in invalid_envelopes:
        _write_raw_envelope(cache, key, envelope)
        assert cache.read(key) is None
    _write_raw_entry(
        cache,
        key,
        f'{{"schema_version":{TUNING_CACHE_SCHEMA_VERSION},"key":"'
        + key
        + '","created_at":NaN,"payload":{"value":1}}',
    )
    assert cache.read(key) is None


@pytest.mark.parametrize(
    "key",
    ["", "0" * 63, "G" * 64, "../escape", "0" * 64 + "/extra"],
)
def test_cache_rejects_invalid_keys_without_touching_filesystem(
    tmp_path: Path, key: str
) -> None:
    """Non-canonical keys are rejected by read, write and delete."""
    cache = TuningCache(tmp_path / "tuning")
    with pytest.raises(ValueError, match="cache key"):
        cache.read(key)
    with pytest.raises(ValueError, match="cache key"):
        cache.write(key, {"value": 1})
    with pytest.raises(ValueError, match="cache key"):
        cache.delete(key)
    assert not cache.root.exists()


def test_cache_write_rejects_invalid_timestamp_and_payload(
    tmp_path: Path,
) -> None:
    """Timestamps and non-strict-JSON payloads are rejected before writing."""
    cache = TuningCache(tmp_path / "tuning")
    key = cache_key_for({"entry": "invalid-write"})
    for timestamp in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="created_at"):
            cache.write(key, {"value": 1}, created_at=timestamp)
    with pytest.raises(ValueError, match="Out of range float values"):
        cache.write(key, {"value": float("nan")})
    assert not cache.root.exists()


def test_cache_write_failure_preserves_existing_entry_and_cleans_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed atomic replace leaves the old entry and removes the temporary file."""
    cache = TuningCache(tmp_path / "tuning")
    key = cache_key_for({"entry": "atomic"})
    cache.write(key, {"version": 1})

    def failing_replace(source: Path, destination: Path) -> None:
        """Raise an I/O error to simulate a failed atomic replacement."""
        raise OSError(f"cannot replace {source} with {destination}")

    monkeypatch.setattr(cache_module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="cannot replace"):
        cache.write(key, {"version": 2})
    loaded = cache.read(key)
    assert loaded is not None
    assert loaded.payload == {"version": 1}
    assert [path.name for path in cache.root.iterdir()] == [f"{key}.json"]
