from __future__ import annotations
from typing import Any


class CacheManager:
    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}

    def _make_key(self, dataset_hash: str, column: str, method: str) -> str:
        return f"{dataset_hash}_{column}_{method}"

    def get(self, dataset_hash: str, column: str, method: str) -> Any | None:
        return self._cache.get(self._make_key(dataset_hash, column, method))

    def set(self, dataset_hash: str, column: str, method: str, value: Any) -> None:
        self._cache[self._make_key(dataset_hash, column, method)] = value

    def clear(self) -> None:
        self._cache.clear()