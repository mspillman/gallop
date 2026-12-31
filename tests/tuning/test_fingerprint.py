"""Tests for canonical JSON encoding and stable payload fingerprints."""

from __future__ import annotations

import hashlib

import pytest

from gallop.tuning import canonical_json, payload_fingerprint


def test_canonical_json_sorts_nested_keys_and_omits_whitespace() -> None:
    """Canonical JSON is independent of dictionary insertion order at every depth."""
    first = {"zeta": [{"b": 2, "a": 1}], "alpha": {"y": True, "x": None}}
    second = {"alpha": {"x": None, "y": True}, "zeta": [{"a": 1, "b": 2}]}
    expected = '{"alpha":{"x":null,"y":true},"zeta":[{"a":1,"b":2}]}'
    assert canonical_json(first) == expected
    assert canonical_json(second) == expected


def test_canonical_json_encodes_tuples_like_lists_and_escapes_unicode() -> None:
    """Equivalent sequence containers encode identically and non-ASCII text is escaped."""
    assert canonical_json({"values": (1, 2)}) == canonical_json({"values": [1, 2]})
    assert canonical_json({"label": "café"}) == '{"label":"caf\\u00e9"}'


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_rejects_non_finite_floats(value: float) -> None:
    """Non-finite floats are rejected instead of encoding non-standard JSON."""
    with pytest.raises(ValueError, match="Out of range float values"):
        canonical_json({"value": value})


def test_canonical_json_rejects_non_json_values() -> None:
    """Non-serialisable Python objects fail with a clear type error."""
    with pytest.raises(TypeError):
        canonical_json({"value": object()})


def test_payload_fingerprint_matches_sha256_of_canonical_json() -> None:
    """The fingerprint is the SHA-256 digest of the canonical JSON encoding."""
    payload = {"settings": {"b": 2, "a": 1}, "structure": {"atoms": 12}}
    expected = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    fingerprint = payload_fingerprint(payload)
    assert fingerprint == expected
    assert len(fingerprint) == 64
    assert fingerprint == fingerprint.lower()


def test_payload_fingerprint_is_order_independent_and_change_sensitive() -> None:
    """Reordered equivalent payloads share a fingerprint; changed values do not."""
    first = {"settings": {"loss": "sum", "seed": 7}, "structure": {"atoms": 12}}
    reordered = {"structure": {"atoms": 12}, "settings": {"seed": 7, "loss": "sum"}}
    changed = {"settings": {"loss": "sse", "seed": 7}, "structure": {"atoms": 12}}
    assert payload_fingerprint(first) == payload_fingerprint(reordered)
    assert payload_fingerprint(first) != payload_fingerprint(changed)
