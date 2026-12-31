"""Canonical JSON serialisation and stable payload fingerprints.

Structure, settings and hardware payloads are fingerprinted through a single
canonical JSON encoding so logically identical dictionaries produce identical
SHA-256 digests regardless of insertion order or insignificant whitespace.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(payload: Any) -> str:
    """Return canonical JSON text for a JSON-serialisable payload.

    Dictionary keys are sorted recursively, separators carry no insignificant
    whitespace, non-ASCII characters are escaped and non-finite floats are
    rejected. Lists and tuples both encode as JSON arrays, so equivalent
    payloads produce byte-identical text.

    Args:
        payload: JSON-serialisable value (nested mappings, sequences,
            strings, numbers, booleans or None).

    Returns:
        Canonical JSON text suitable for hashing or persistence.

    Raises:
        TypeError: If the payload contains a value that is not JSON
            serialisable.
        ValueError: If the payload contains ``NaN`` or an infinite float.
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def payload_fingerprint(payload: Any) -> str:
    """Return the lowercase SHA-256 hex digest of a JSON-serialisable payload.

    Args:
        payload: JSON-serialisable structure, settings, hardware or probe
            payload to fingerprint.

    Returns:
        Stable 64-character lowercase hexadecimal SHA-256 digest of
        :func:`canonical_json` output.

    Raises:
        TypeError: If the payload contains a value that is not JSON
            serialisable.
        ValueError: If the payload contains ``NaN`` or an infinite float.
    """
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
