from __future__ import annotations
from typing import Callable, Any


class ReplayEngine:
    def __init__(self) -> None:
        self.steps: list[tuple[Callable, tuple, dict]] = []

    def record(self, func: Callable, *args: Any, **kwargs: Any) -> None:
        self.steps.append((func, args, kwargs))

    def replay(self) -> list[Any]:
        results = []
        for func, args, kwargs in self.steps:
            results.append(func(*args, **kwargs))
        return results