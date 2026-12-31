"""Schema-versioned JSON cache for tuning probe results.

Callers supply the cache directory (for example a workspace or user-library
subdirectory); this module never hardcodes a user path. Entries carry a schema
version, canonical key and creation timestamp in a JSON envelope written
atomically with a temporary file and :func:`os.replace`. Missing, corrupt,
mismatched or obsolete-schema entries are reported as cache misses.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gallop.tuning.fingerprint import payload_fingerprint

TUNING_CACHE_SCHEMA_VERSION = 1
_CACHE_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")


def cache_key_for(payload: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 cache key for a JSON-serialisable payload.

    The digest is computed from the canonical JSON encoding, so dictionary
    insertion order and insignificant whitespace do not change the key.

    Args:
        payload: JSON-serialisable cache-key payload such as hardware,
            runtime, structure fingerprint and performance-relevant settings.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        TypeError: If the payload contains a non-JSON-serialisable value.
        ValueError: If the payload contains ``NaN`` or an infinite float.
    """
    return payload_fingerprint(payload)


def _reject_json_constant(token: str) -> None:
    """Reject non-standard JSON constants such as ``NaN`` and ``Infinity``."""
    raise ValueError(f"invalid JSON constant {token!r}")


@dataclass(frozen=True, slots=True)
class TuningCacheEntry:
    """Validated cache envelope read from or written to disk.

    Attributes:
        key: Canonical SHA-256 key the entry is stored under.
        schema_version: Cache envelope schema version.
        created_at: Unix epoch timestamp in seconds when the entry was written.
        payload: JSON object payload stored under the key.
    """

    key: str
    schema_version: int
    created_at: float
    payload: dict[str, Any]


class TuningCache:
    """Persistent JSON cache rooted at a caller-supplied directory."""

    def __init__(self, root: Path | str) -> None:
        """Create a cache view rooted at ``root`` without touching the filesystem.

        Args:
            root: Directory under which ``<cache_key>.json`` entries are
                stored. The directory is created lazily on first write.
        """
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """Return the caller-supplied cache directory path."""
        return self._root

    def _entry_path(self, key: str) -> Path:
        """Validate a canonical cache key and return its JSON entry path."""
        if _CACHE_KEY_PATTERN.fullmatch(key) is None:
            raise ValueError(
                "cache key must be a lowercase 64-character hexadecimal SHA-256 digest"
            )
        return self._root / f"{key}.json"

    def read(self, key: str) -> TuningCacheEntry | None:
        """Read and validate one cache entry, returning None on any miss.

        Missing files, unreadable or malformed JSON, non-object envelopes,
        schema-version mismatches, key mismatches, invalid timestamps and
        non-object payloads are all treated as clean cache misses.

        Args:
            key: Lowercase 64-character hexadecimal cache key.

        Returns:
            The validated cache entry, or None when no usable entry exists.

        Raises:
            ValueError: If ``key`` is not a valid canonical SHA-256 digest.
        """
        path = self._entry_path(key)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        try:
            envelope = json.loads(text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(envelope, dict):
            return None
        schema_version = envelope.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != TUNING_CACHE_SCHEMA_VERSION
        ):
            return None
        if envelope.get("key") != key:
            return None
        created_at = envelope.get("created_at")
        if (
            isinstance(created_at, bool)
            or not isinstance(created_at, (int, float))
            or not math.isfinite(created_at)
            or created_at < 0.0
        ):
            return None
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            return None
        return TuningCacheEntry(
            key=key,
            schema_version=schema_version,
            created_at=float(created_at),
            payload=payload,
        )

    def write(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        created_at: float | None = None,
    ) -> TuningCacheEntry:
        """Atomically write a schema-versioned JSON cache entry.

        The JSON envelope is serialised before touching the filesystem, then
        written to a temporary file in the cache directory, flushed and
        persisted before :func:`os.replace` swaps it into place. A failed
        write removes the temporary file and leaves any existing entry
        untouched.

        Args:
            key: Lowercase 64-character hexadecimal cache key.
            payload: JSON object payload to store under the key.
            created_at: Optional Unix epoch timestamp in seconds; defaults to
                the current time.

        Returns:
            The cache entry that was written.

        Raises:
            ValueError: If ``key`` is invalid, ``created_at`` is not a finite
                non-negative timestamp, or the payload cannot be encoded with
                strict JSON rules.
            TypeError: If the payload contains a non-JSON-serialisable value.
            OSError: If the cache directory or atomic file replacement fails.
        """
        target = self._entry_path(key)
        timestamp = time.time() if created_at is None else created_at
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or timestamp < 0.0
        ):
            raise ValueError("created_at must be a finite non-negative timestamp")
        stored_payload = dict(payload)
        envelope = {
            "schema_version": TUNING_CACHE_SCHEMA_VERSION,
            "key": key,
            "created_at": float(timestamp),
            "payload": stored_payload,
        }
        serialised = json.dumps(
            envelope,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        self._root.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._root,
                prefix=f".{key}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(serialised)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, target)
        except BaseException:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise
        return TuningCacheEntry(
            key=key,
            schema_version=TUNING_CACHE_SCHEMA_VERSION,
            created_at=float(timestamp),
            payload=stored_payload,
        )

    def delete(self, key: str) -> bool:
        """Delete one cache entry if present.

        Args:
            key: Lowercase 64-character hexadecimal cache key.

        Returns:
            True when an entry existed and was removed, False when no entry
            existed.

        Raises:
            ValueError: If ``key`` is not a valid canonical SHA-256 digest.
        """
        path = self._entry_path(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True
