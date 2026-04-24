"""
adaptive_selector.py — UCB1 multi-armed bandit repair selector.

Core patent-relevant mechanism (Claim 1):
    Maintains one UCB1 bandit per (column_dtype, missingness_class) partition.
    Each arm corresponds to a repair method.
    Arms are updated via strategy_learner feedback.
    Cold-start arms are initialised with the confidence_score as prior mean.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from config import config
from utils import AnomalyReport, QualityProfile, RepairCandidate, make_arm_id

logger = structlog.get_logger(__name__)


@dataclass
class ArmStats:
    """Per-arm UCB1 statistics."""
    method: str
    pull_count: int = 0
    total_reward: float = 0.0
    mean_reward: float = 0.0

    def ucb_score(self, total_pulls: int, exploration_constant: float) -> float:
        """
        Compute UCB1 score for this arm.

        UCB1 formula: mean_reward + C * sqrt(ln(total_pulls) / pull_count)

        Args:
            total_pulls: Total pulls across all arms in this partition.
            exploration_constant: UCB1 exploration constant C.

        Returns:
            UCB1 score (higher = prefer this arm).
        """
        if self.pull_count == 0:
            return float("inf")  # Always explore unpulled arms first
        bonus = exploration_constant * math.sqrt(
            math.log(total_pulls + 1) / self.pull_count
        )
        return self.mean_reward + bonus


class PartitionBandit:
    """
    UCB1 bandit for a single (dtype, missingness_class) partition.

    Maintains one ArmStats per repair method registered in this partition.
    """

    def __init__(self, partition_key: str, exploration_constant: float):
        self.partition_key = partition_key
        self.exploration_constant = exploration_constant
        self.arms: dict[str, ArmStats] = {}  # method → ArmStats
        self.total_pulls: int = 0

    def register_arm(self, method: str, initial_mean: float = 0.5) -> None:
        """
        Register a repair method as an arm. No-op if already registered.

        Args:
            method: Repair method string.
            initial_mean: Prior mean reward for cold-start arm.
        """
        if method not in self.arms:
            self.arms[method] = ArmStats(
                method=method,
                pull_count=config.bandit_cold_start_pulls,
                total_reward=initial_mean * config.bandit_cold_start_pulls,
                mean_reward=initial_mean,
            )
            self.total_pulls += config.bandit_cold_start_pulls

    def select(self, available_methods: list[str]) -> str:
        """
        Select the arm with the highest UCB1 score.

        Args:
            available_methods: Methods available for this repair (eligible candidates).

        Returns:
            Selected method string.
        """
        if not available_methods:
            raise ValueError("No available methods to select from")

        # Register any unseen methods
        for method in available_methods:
            self.register_arm(method)

        scores = {
            m: self.arms[m].ucb_score(self.total_pulls, self.exploration_constant)
            for m in available_methods
        }

        selected = max(scores, key=lambda m: scores[m])
        is_exploration = scores[selected] == float("inf")

        logger.debug(
            "UCB1 arm selected",
            partition=self.partition_key,
            selected=selected,
            scores={m: round(v, 4) if v != float("inf") else "inf" for m, v in scores.items()},
            mode="explore" if is_exploration else "exploit",
        )

        return selected

    def update(self, method: str, reward: float) -> None:
        """
        Update arm statistics after receiving a reward signal.

        Args:
            method: The method that was applied.
            reward: Reward signal (+1.0, +0.3, or -1.0).
        """
        if method not in self.arms:
            self.register_arm(method)

        arm = self.arms[method]
        arm.pull_count += 1
        arm.total_reward += reward
        arm.mean_reward = arm.total_reward / arm.pull_count
        self.total_pulls += 1

        logger.debug(
            "UCB arm updated",
            partition=self.partition_key,
            method=method,
            reward=reward,
            new_mean=round(arm.mean_reward, 4),
            pull_count=arm.pull_count,
        )

    def get_stats(self) -> dict:
        """Return serialisable arm statistics."""
        return {
            "partition_key": self.partition_key,
            "total_pulls": self.total_pulls,
            "arms": {
                m: {
                    "pull_count": s.pull_count,
                    "mean_reward": round(s.mean_reward, 4),
                    "total_reward": round(s.total_reward, 4),
                }
                for m, s in self.arms.items()
            },
        }


class AdaptiveSelector:
    """
    Partition-aware UCB1 bandit repair selector.

    Maintains one PartitionBandit per (dtype, missingness_class) cell.
    Partitions are created lazily on first encounter.

    Usage:
        selector = AdaptiveSelector()
        chosen = selector.select(candidates, profile, anomaly)
        # ... apply repair, collect feedback ...
        selector.update_arm(arm_id, reward)
    """

    def __init__(self):
        self._bandits: dict[str, PartitionBandit] = {}
        self._exploration_constant = config.ucb_exploration_constant

    def _get_or_create_bandit(self, dtype: str, missingness_class: str) -> PartitionBandit:
        """Get existing bandit or create a new one for this partition."""
        key = f"{dtype}__{missingness_class}"
        if key not in self._bandits:
            self._bandits[key] = PartitionBandit(key, self._exploration_constant)
            logger.info("new bandit partition created", partition=key)
        return self._bandits[key]

    def select(
        self,
        candidates: list[RepairCandidate],
        profile: QualityProfile,
        anomaly: AnomalyReport,
    ) -> RepairCandidate | None:
        """
        Select the best repair candidate using UCB1 within the appropriate partition.

        Cold-start: if a method arm has zero pulls, its UCB score is +inf
        (i.e., it will be explored first). After first pull, the confidence_score
        is used as the prior mean.

        Args:
            candidates: List of scored RepairCandidates for one column.
            profile: QualityProfile for the column (provides dtype).
            anomaly: AnomalyReport (provides missingness_class).

        Returns:
            Selected RepairCandidate, or None if no eligible candidates.
        """
        eligible = [c for c in candidates if c.is_eligible and c.repaired_values]
        if not eligible:
            logger.warning("no eligible candidates for adaptive selection", column=profile.column)
            return None

        dtype = profile.dtype
        missingness_class = anomaly.missingness_class
        bandit = self._get_or_create_bandit(dtype, missingness_class)

        # Register all eligible arms with confidence_score as prior mean
        for c in eligible:
            bandit.register_arm(c.method, initial_mean=c.confidence_score)

        available_methods = [c.method for c in eligible]
        selected_method = bandit.select(available_methods)

        # Return the candidate matching selected method
        method_map = {c.method: c for c in eligible}
        selected_candidate = method_map.get(selected_method)

        if selected_candidate is None:
            # Fallback to highest confidence if method not found
            selected_candidate = max(eligible, key=lambda c: c.confidence_score)

        logger.info(
            "adaptive selector chose candidate",
            column=profile.column,
            method=selected_candidate.method,
            confidence=selected_candidate.confidence_score,
            partition=f"{dtype}__{missingness_class}",
        )

        return selected_candidate

    def update_arm(self, arm_id: str, reward: float) -> None:
        """
        Update the UCB arm corresponding to a bandit_arm_id.

        arm_id format: "{dtype}__{missingness_class}__{method}"

        Args:
            arm_id: Arm identifier string from RepairAction.bandit_arm_id.
            reward: Reward signal.
        """
        parts = arm_id.split("__")
        if len(parts) != 3:
            logger.error("invalid arm_id format", arm_id=arm_id)
            return

        dtype, missingness_class, method = parts
        bandit = self._get_or_create_bandit(dtype, missingness_class)
        bandit.update(method, reward)

    def update_from_cv(self, arm_id: str, cv_mean: float, cv_std: float) -> float:
        """
        Update reward using cross-validation performance.
        reward = cross_val_score_after_pipeline
        Specifically: mean_score - std_score
        """
        reward = cv_mean - cv_std
        self.update_arm(arm_id, reward)
        return reward

    def get_arm_stats(self) -> dict:
        """
        Return all bandit arm statistics — useful for experiment_runner analysis.

        Returns:
            Dict keyed by partition_key, containing arm stats.
        """
        return {key: bandit.get_stats() for key, bandit in self._bandits.items()}

    def get_arm_stats_for_column(self, dtype: str, missingness_class: str) -> dict:
        """Return arm stats for a specific partition."""
        key = f"{dtype}__{missingness_class}"
        if key not in self._bandits:
            return {}
        return self._bandits[key].get_stats()

    def save_state(self, path: Path) -> None:
        """
        Persist bandit state to a JSON file.

        Args:
            path: Output file path.
        """
        state = {
            "exploration_constant": self._exploration_constant,
            "bandits": {
                key: {
                    "total_pulls": b.total_pulls,
                    "arms": {
                        m: {"pull_count": s.pull_count, "total_reward": s.total_reward, "mean_reward": s.mean_reward}
                        for m, s in b.arms.items()
                    },
                }
                for key, b in self._bandits.items()
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2))
        logger.info("bandit state saved", path=str(path))

    def load_state(self, path: Path) -> None:
        """
        Load bandit state from a JSON file.

        Args:
            path: Input file path.
        """
        path = Path(path)
        if not path.exists():
            logger.warning("bandit state file not found", path=str(path))
            return

        state = json.loads(path.read_text())
        self._exploration_constant = state.get("exploration_constant", config.ucb_exploration_constant)

        for key, bdata in state.get("bandits", {}).items():
            dtype, missingness_class = key.split("__", 1)
            bandit = self._get_or_create_bandit(dtype, missingness_class)
            bandit.total_pulls = bdata.get("total_pulls", 0)
            for method, arm_data in bdata.get("arms", {}).items():
                bandit.arms[method] = ArmStats(
                    method=method,
                    pull_count=arm_data["pull_count"],
                    total_reward=arm_data["total_reward"],
                    mean_reward=arm_data["mean_reward"],
                )

        logger.info("bandit state loaded", path=str(path), n_partitions=len(self._bandits))


# Module-level singleton for use across the pipeline
adaptive_selector = AdaptiveSelector()