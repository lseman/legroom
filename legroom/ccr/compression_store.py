"""Compression store — stores and retrieves compressed content."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any


class RetrievalLease:
    """Idempotent lifetime handle protecting referenced originals from eviction."""

    def __init__(self, store: CompressionStore, keys: tuple[str, ...]) -> None:
        self._store = store
        self._keys = keys
        self._closed = False

    def close(self) -> None:
        with self._store._lock:
            if self._closed:
                return
            self._closed = True
            for key in self._keys:
                count = self._store._pins[key] - 1
                if count:
                    self._store._pins[key] = count
                else:
                    del self._store._pins[key]


class CompressionStore:
    """Stores compressed content for retrieval via CCR."""

    def __init__(self, max_entries: int = 1000, max_bytes: int | None = 64 * 1024 * 1024) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        if max_bytes is not None and (isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer or None")
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._bytes = 0
        self._evictions = 0
        self._pins: dict[str, int] = {}
        self._lock = threading.RLock()

    def store(
        self,
        original: str,
        compressed: str,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        compression_strategy: str | None = None,
        explicit_hash: str | None = None,
    ) -> str:
        """Store compressed content, return hash key.

        Callers may pass `explicit_hash` (e.g. a hash already quoted to the
        model in a marker) so the stored key matches what the model was told
        to retrieve. Otherwise a hash is derived from the content.
        """
        if explicit_hash is not None and (
            not isinstance(explicit_hash, str) or not 1 <= len(explicit_hash) <= 64
            or any(character not in "0123456789abcdef" for character in explicit_hash)
        ):
            raise ValueError("explicit_hash must be 1 to 64 lowercase hexadecimal characters")
        original_bytes = original.encode("utf-8")
        size_before, size_after = len(original_bytes), len(compressed.encode("utf-8"))
        size = size_before + size_after
        if self._max_bytes is not None and size > self._max_bytes:
            raise ValueError("content exceeds the retrieval store byte capacity")
        content_hash = explicit_hash if explicit_hash is not None else hashlib.sha256(original_bytes).hexdigest()[:16]
        entry = {
            "original": original, "compressed": compressed,
            "size_before": size_before, "size_after": size_after,
            "tool_name": tool_name, "tool_call_id": tool_call_id,
            "compression_strategy": compression_strategy,
        }
        with self._lock:
            previous = self._store.get(content_hash)
            if previous is not None and previous["original"] != original:
                raise ValueError("a retrieval hash cannot replace different original content")
            if not self._admit_locked({content_hash: entry}):
                raise ValueError("retrieval store capacity is occupied by active leases")
        return content_hash

    def _admit_locked(self, entries: dict[str, dict[str, Any]]) -> bool:
        # Plan only size changes and necessary victims. Copying the full LRU
        # for every write makes filling a large store quadratic even when no
        # eviction is needed. Validate the complete plan before mutating state.
        size = self._bytes
        count = len(self._store)
        for key, entry in entries.items():
            previous = self._store.get(key)
            if previous is not None:
                if previous["original"] != entry["original"]:
                    return False
                size -= previous["size_before"] + previous["size_after"]
            else:
                count += 1
            size += entry["size_before"] + entry["size_after"]
        victims: list[str] = []
        if count > self._max_entries or (self._max_bytes is not None and size > self._max_bytes):
            for key, entry in self._store.items():
                if key in entries or key in self._pins:
                    continue
                victims.append(key)
                size -= entry["size_before"] + entry["size_after"]
                count -= 1
                if count <= self._max_entries and (self._max_bytes is None or size <= self._max_bytes):
                    break
        if count > self._max_entries or (self._max_bytes is not None and size > self._max_bytes):
            return False
        for key in victims:
            del self._store[key]
        for key, entry in entries.items():
            self._store[key] = entry
            self._store.move_to_end(key)
        self._bytes = size
        self._evictions += len(victims)
        return True

    def acquire(self, hash_keys: tuple[str, ...]) -> RetrievalLease | None:
        """Pin every reference atomically, or return None without pinning any."""
        keys = tuple(dict.fromkeys(hash_keys))
        with self._lock:
            if not all(key in self._store for key in keys):
                return None
            for key in keys:
                self._pins[key] = self._pins.get(key, 0) + 1
                self._store.move_to_end(key)
            return RetrievalLease(self, keys)

    def fork(self) -> CompressionStore:
        """Create an isolated snapshot for speculative compression.

        Entry strings and immutable entry dictionaries are shared until a store
        replaces an entry. LRU order, accounting, and writes remain independent.
        """
        staged = CompressionStore(self._max_entries, self._max_bytes)
        with self._lock:
            staged._store = self._store.copy()
            staged._bytes = self._bytes
        return staged

    def publish(self, staged: CompressionStore, hash_keys: tuple[str, ...]) -> bool:
        """Atomically admit exactly the selected candidate's references.

        Preserve originals on collisions or insufficient capacity. Unselected
        speculative writes never enter the live store. No staged lock is held
        while acquiring the destination lock.
        """
        with staged._lock:
            entries = {key: staged._store.get(key) for key in dict.fromkeys(hash_keys)}
        if any(entry is None for entry in entries.values()):
            return False
        available = {key: entry for key, entry in entries.items() if entry is not None}
        with self._lock:
            return self._admit_locked(available)

    def retrieve(self, hash_key: str) -> str | None:
        """Retrieve original content by hash key."""
        with self._lock:
            entry = self._store.get(hash_key)
            if entry is None:
                return None
            self._store.move_to_end(hash_key)
            return entry["original"]

    def contains_all(self, hash_keys: tuple[str, ...]) -> bool:
        """Return whether every cached CCR reference is still retrievable."""
        with self._lock:
            if not all(hash_key in self._store for hash_key in hash_keys):
                return False
            for hash_key in hash_keys:
                self._store.move_to_end(hash_key)
            return True

    def get_stats(self) -> dict[str, Any]:
        """Return store statistics."""
        with self._lock:
            total_before = sum(e["size_before"] for e in self._store.values())
            total_after = sum(e["size_after"] for e in self._store.values())
            return {
                "entries": len(self._store),
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "total_bytes": self._bytes,
                "evictions": self._evictions,
                "leased_entries": len(self._pins),
                "leased_references": sum(self._pins.values()),
                "total_bytes_before": total_before,
                "total_bytes_after": total_after,
                "savings": total_before - total_after if total_before > 0 else 0,
            }
