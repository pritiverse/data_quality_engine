"""
transfer_learning.py — Schema-based strategy transfer.

Transfers learned UCB bandit stats from a source dataset to a new target
dataset based on mapping identical semantic dtypes and missingness classes.
"""

from __future__ import annotations

import structlog
from adaptive_selector import AdaptiveSelector

logger = structlog.get_logger(__name__)


def transfer_strategies(
    source_selector: AdaptiveSelector,
    target_selector: AdaptiveSelector,
    partition_mapping: dict[str, str]
) -> int:
    """
    Transfer knowledge (mean rewards) from one adaptive selector to another.
    
    Args:
        source_selector: The selector with historical data.
        target_selector: The new selector to bootstrap.
        partition_mapping: Dict mapping source partition_key -> target partition_key.
    """
    transferred = 0
    for src_key, tgt_key in partition_mapping.items():
        if src_key in source_selector._bandits:
            src_bandit = source_selector._bandits[src_key]
            dtype, missingness = tgt_key.split("__", 1)
            tgt_bandit = target_selector._get_or_create_bandit(dtype, missingness)
            
            for method, arm in src_bandit.arms.items():
                tgt_bandit.register_arm(method, initial_mean=max(0.5, arm.mean_reward))
                transferred += 1
                
    logger.info("strategy transfer complete", strategies_transferred=transferred)
    return transferred