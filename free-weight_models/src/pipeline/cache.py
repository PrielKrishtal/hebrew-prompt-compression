"""Persist and retrieve raw LLM call results using deterministic cache keys."""

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    """Stores one JSON file per unique (model, prompt, case, rate, attempt) call."""

    def __init__(self, cache_dir: Path) -> None:
        """Create the cache directory if it does not already exist.

        Args:
            cache_dir: Directory where cache entries are stored.
        """
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        """Create a stable key from the parameters that may affect a model response.

        Args:
            payload: JSON-serializable request parameters.

        Returns:
            The first 16 hexadecimal characters of the payload's SHA-256 hash.
        """
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def _path(self, prefix: str, key: str) -> Path:
        """Build the path for one cache entry.

        Args:
            prefix: Model-specific cache filename prefix.
            key: Deterministic cache key.

        Returns:
            The JSON file path for the cache entry.
        """
        return self.cache_dir / f"{prefix}_{key}.json"

    def get(self, prefix: str, key: str) -> dict[str, Any] | None:
        """Load a cached result when its entry exists.

        Args:
            prefix: Model-specific cache filename prefix.
            key: Deterministic cache key.

        Returns:
            The cached JSON object, or `None` if no entry exists.
        """
        path = self._path(prefix, key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, prefix: str, key: str, value: dict[str, Any]) -> None:
        """Write a result to its cache file.

        Args:
            prefix: Model-specific cache filename prefix.
            key: Deterministic cache key.
            value: JSON-serializable result to store.

        Returns:
            None.
        """
        path = self._path(prefix, key)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")