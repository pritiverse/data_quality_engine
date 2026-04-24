"""
strategy_pruner.py — Prune low-reward bandit arms.

Trims repair methods that consistently yield negative rewards
after a sufficient exploration period.
"""

from __future__ import annotations

import structlog
from adaptive_selector import AdaptiveSelector

logger = structlog.get_logger(__name__)


def prune_low_reward_arms(
    selector: AdaptiveSelector,
    min_pulls: int = 10,
    reward_threshold: float = -0.5
) -> int:
    """
    Remove arms from the AdaptiveSelector that consistently perform poorly.
    """
    pruned_count = 0
    for partition_key, bandit in list(selector._bandits.items()):
        to_remove = []
        for method, arm in bandit.arms.items():
            if arm.pull_count >= min_pulls and arm.mean_reward < reward_threshold:
                to_remove.append(method)
        
        for method in to_remove:
            del bandit.arms[method]
            pruned_count += 1
            logger.info("pruned poorly performing arm", partition=partition_key, method=method)
            
    if pruned_count > 0:
        logger.info("strategy pruning complete", total_pruned=pruned_count)
    return pruned_count