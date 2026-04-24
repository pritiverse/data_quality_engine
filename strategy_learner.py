"""
strategy_learner.py — Convert user feedback into UCB bandit reward signals.

Reward mapping:
    accepted  → +1.0 (full reward)
    corrected → +0.3 (partial credit — system got it close but not perfect)
    rejected  → -1.0 (negative reward)

Calls adaptive_selector.update_arm() to propagate reward into the correct partition.
"""

from __future__ import annotations

import structlog

from adaptive_selector import AdaptiveSelector
from feedback_logger import FeedbackLogger
from utils import RepairAction

logger = structlog.get_logger(__name__)

# Reward signal mapping
REWARD_MAP: dict[str, float] = {
    "accepted": 1.0,
    "corrected": 0.3,
    "rejected": -1.0,
}


class StrategyLearner:
    """
    Processes feedback events and updates the UCB bandit arm scores.

    Maintains per-method running stats independently of the bandit, which
    enables simple analysis of which methods are globally preferred.
    """

    def __init__(self, adaptive_selector: AdaptiveSelector, feedback_logger: FeedbackLogger):
        self.selector = adaptive_selector
        self.feedback_logger = feedback_logger
        # Global method stats (not partitioned — for reporting only)
        self._method_stats: dict[str, dict] = {}

    def process_feedback(
        self,
        action: RepairAction,
        user_action: str,
        dataset_hash: str = "",
        dtype: str = "",
        missingness_class: str = "",
    ) -> float:
        """
        Process a user feedback event.

        Steps:
            1. Convert user_action to reward signal
            2. Log event to feedback store
            3. Update UCB bandit arm
            4. Update global method stats

        Args:
            action: The RepairAction that received feedback.
            user_action: 'accepted' | 'rejected' | 'corrected'
            dataset_hash: Input DataFrame fingerprint.
            dtype: Semantic column type.
            missingness_class: Missingness classification.

        Returns:
            Reward signal applied.

        Raises:
            ValueError: If user_action is not in REWARD_MAP.
        """
        if user_action not in REWARD_MAP:
            raise ValueError(
                f"Invalid user_action '{user_action}'. Must be one of {list(REWARD_MAP.keys())}"
            )

        reward = REWARD_MAP[user_action]

        # Log to feedback store (may raise DriftEvent)
        try:
            self.feedback_logger.log(
                action=action,
                user_action=user_action,
                reward=reward,
                dataset_hash=dataset_hash,
                dtype=dtype,
                missingness_class=missingness_class,
            )
        except Exception as drift_err:
            # DriftEvent is raised from feedback_logger — propagate it
            from utils import DriftEvent
            if isinstance(drift_err, DriftEvent):
                raise
            logger.error("feedback logging error", error=str(drift_err))

        # Update UCB bandit
        self.selector.update_arm(action.bandit_arm_id, reward)

        # Update global method stats
        self._update_method_stats(action.method, reward)

        logger.info(
            "feedback processed",
            column=action.column,
            method=action.method,
            user_action=user_action,
            reward=reward,
            arm_id=action.bandit_arm_id,
        )

        return reward

    def _update_method_stats(self, method: str, reward: float) -> None:
        """Update global (non-partitioned) method statistics."""
        if method not in self._method_stats:
            self._method_stats[method] = {
                "pull_count": 0,
                "total_reward": 0.0,
                "mean_reward": 0.0,
                "n_accepted": 0,
                "n_rejected": 0,
                "n_corrected": 0,
            }
        stats = self._method_stats[method]
        stats["pull_count"] += 1
        stats["total_reward"] += reward
        stats["mean_reward"] = stats["total_reward"] / stats["pull_count"]
        if reward >= 1.0:
            stats["n_accepted"] += 1
        elif reward < 0:
            stats["n_rejected"] += 1
        else:
            stats["n_corrected"] += 1

    def get_method_leaderboard(self) -> list[dict]:
        """
        Return global method stats sorted by mean reward descending.

        Returns:
            List of dicts with method stats, sorted best-first.
        """
        rows = [
            {"method": method, **stats}
            for method, stats in self._method_stats.items()
        ]
        return sorted(rows, key=lambda r: r["mean_reward"], reverse=True)

    def get_stats_for_method(self, method: str) -> dict:
        """Return stats for a single method."""
        return self._method_stats.get(method, {})