"""
parallel_executor.py — Parallel processing utility.

Executes independent column-level repair tasks concurrently.
"""

from __future__ import annotations

import concurrent.futures
from typing import Any, Callable
import structlog

logger = structlog.get_logger(__name__)


def execute_in_parallel(
    tasks: list[tuple[Callable, tuple, dict]],
    max_workers: int = 4
) -> list[Any]:
    """
    Execute a list of tasks in parallel using a ProcessPoolExecutor.
    """
    results = []
    if not tasks:
        return results
        
    logger.info("starting parallel execution", n_tasks=len(tasks), workers=max_workers)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(func, *args, **kwargs) for func, args, kwargs in tasks]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            
    return results