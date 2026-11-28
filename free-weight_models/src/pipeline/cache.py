"""Deterministic on-disk cache for raw LLM calls."""

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    """Stores one JSON file per unique (model, prompt, case, rate, attempt) call."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        """Hash every parameter that could change the model's output."""
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def _path(self, prefix: str, key: str) -> Path:
        return self.cache_dir / f"{prefix}_{key}.json"

    def get(self, prefix: str, key: str) -> dict[str, Any] | None:
        path = self._path(prefix, key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, prefix: str, key: str, value: dict[str, Any]) -> None:
        path = self._path(prefix, key)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")