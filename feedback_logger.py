"""
feedback_logger.py — Dual-sink feedback store with PSI drift detection.

Writes every feedback event to both:
    - SQLite operational store (feedback.db)
    - Parquet analytics sink (feedback.parquet)

Every config.feedback_batch_size events, runs a PSI check on the confidence
score distribution. If PSI > config.psi_drift_threshold, emits a DriftEvent
and invalidates the affected column's model.

Patent-relevant mechanism (Claim 4 — Dual-Sink Feedback with Drift Detection).
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from config import config
from utils import DriftEvent, RepairAction

logger = structlog.get_logger(__name__)


class FeedbackLogger:
    """
    Manages dual-sink feedback storage and PSI-based drift detection.

    Events are written to both SQLite (operational) and Parquet (analytics).
    After every config.feedback_batch_size events, PSI is computed against
    the baseline distribution (first batch). Drift triggers model invalidation.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        parquet_path: Path | None = None,
    ):
        self.db_path = Path(db_path or config.feedback_db_path)
        self.parquet_path = Path(parquet_path or config.feedback_parquet_path)
        self._event_count: int = 0
        self._baseline_scores: list[float] | None = None
        self._pending_rows: list[dict] = []
        self._init_db()

    def _init_db(self) -> None:
        """Initialise SQLite schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback_events (
                    event_id TEXT PRIMARY KEY,
                    column TEXT NOT NULL,
                    dtype TEXT,
                    missingness_class TEXT,
                    method TEXT NOT NULL,
                    bandit_arm_id TEXT,
                    confidence REAL,
                    reward REAL,
                    user_action TEXT,
                    dataset_hash TEXT,
                    timestamp TEXT NOT NULL
                )
            """)
            conn.commit()

    def log(
        self,
        action: RepairAction,
        user_action: str,
        reward: float,
        dataset_hash: str = "",
        dtype: str = "",
        missingness_class: str = "",
    ) -> str:
        """
        Log a feedback event to both SQLite and the pending Parquet buffer.

        Args:
            action: The RepairAction that was applied.
            user_action: 'accepted' | 'rejected' | 'corrected'
            reward: Reward signal computed by strategy_learner.
            dataset_hash: Fingerprint of the input DataFrame.
            dtype: Semantic column type (for partition key).
            missingness_class: Missingness class (for partition key).

        Returns:
            event_id string.

        Raises:
            DriftEvent: If PSI exceeds threshold after this event.
        """
        event_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()

        row = {
            "event_id": event_id,
            "column": action.column,
            "dtype": dtype or "",
            "missingness_class": missingness_class or action.bandit_arm_id.split("__")[1] if "__" in action.bandit_arm_id else "",
            "method": action.method,
            "bandit_arm_id": action.bandit_arm_id,
            "confidence": action.confidence,
            "reward": reward,
            "user_action": user_action,
            "dataset_hash": dataset_hash,
            "timestamp": timestamp,
        }

        # Write to SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO feedback_events VALUES (
                    :event_id, :column, :dtype, :missingness_class, :method,
                    :bandit_arm_id, :confidence, :reward, :user_action,
                    :dataset_hash, :timestamp
                )
            """, row)
            conn.commit()

        # Buffer for Parquet
        self._pending_rows.append(row)
        self._event_count += 1

        logger.info(
            "feedback event logged",
            event_id=event_id,
            column=action.column,
            method=action.method,
            user_action=user_action,
            reward=reward,
        )

        # Flush Parquet every 10 events
        if len(self._pending_rows) >= 10:
            self._flush_parquet()

        # PSI drift check every batch_size events
        if self._event_count % config.feedback_batch_size == 0:
            self._check_drift()

        return event_id

    def _flush_parquet(self) -> None:
        """Flush pending rows to the Parquet sink (append mode)."""
        if not self._pending_rows:
            return

        new_df = pd.DataFrame(self._pending_rows)

        if self.parquet_path.exists():
            existing = pd.read_parquet(self.parquet_path)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df

        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(self.parquet_path, index=False)
        self._pending_rows.clear()
        logger.debug("parquet sink flushed", n_events=len(new_df))

    def _check_drift(self) -> None:
        """
        Run PSI on confidence score distribution.

        Baseline = first config.feedback_batch_size events.
        Current = most recent config.feedback_batch_size events.

        Raises:
            DriftEvent: If PSI > config.psi_drift_threshold.
        """
        try:
            df = self.get_feedback_dataframe()
        except Exception:
            return

        if len(df) < config.feedback_batch_size * 2:
            return  # Need at least 2 batches

        confidence_scores = df["confidence"].dropna().values

        baseline = confidence_scores[:config.feedback_batch_size]
        current = confidence_scores[-config.feedback_batch_size:]

        if self._baseline_scores is None:
            self._baseline_scores = list(baseline)

        psi = compute_psi(
            expected=np.array(self._baseline_scores),
            actual=current,
            n_bins=config.psi_n_bins,
        )

        logger.info("PSI drift check", psi=round(psi, 4), threshold=config.psi_drift_threshold)

        if psi > config.psi_drift_threshold:
            # Find most-drifted column
            drifted_cols = df.groupby("column")["confidence"].std().sort_values(ascending=False)
            top_col = drifted_cols.index[0] if len(drifted_cols) > 0 else "unknown"

            logger.warning(
                "DRIFT DETECTED — triggering model invalidation",
                psi=round(psi, 4),
                top_drifted_column=top_col,
            )
            raise DriftEvent(
                f"PSI={psi:.4f} exceeds threshold {config.psi_drift_threshold}. "
                f"Top drifted column: {top_col}"
            )

    def get_feedback_dataframe(self) -> pd.DataFrame:
        """
        Load all feedback events from SQLite into a DataFrame.

        Returns:
            DataFrame with all logged feedback events.
        """
        self._flush_parquet()
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql("SELECT * FROM feedback_events ORDER BY timestamp", conn)

    def get_column_stats(self, column: str) -> dict:
        """
        Return per-method acceptance statistics for a column.

        Args:
            column: Column name.

        Returns:
            Dict with method → {n_accepted, n_rejected, acceptance_rate}.
        """
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql(
                "SELECT method, user_action FROM feedback_events WHERE column = ?",
                conn,
                params=(column,),
            )

        if df.empty:
            return {}

        stats = {}
        for method, group in df.groupby("method"):
            n_accepted = (group["user_action"] == "accepted").sum()
            n_rejected = (group["user_action"] == "rejected").sum()
            total = len(group)
            stats[method] = {
                "n_accepted": int(n_accepted),
                "n_rejected": int(n_rejected),
                "acceptance_rate": round(n_accepted / total, 4) if total > 0 else 0.0,
            }
        return stats


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between two distributions.

    PSI = sum((actual_pct - expected_pct) * ln(actual_pct / expected_pct))

    Interpretation:
        PSI < 0.1:  No significant shift
        PSI 0.1–0.2: Some shift — monitor
        PSI > 0.2:  Significant shift — retrain

    Args:
        expected: Baseline distribution values.
        actual: Current distribution values.
        n_bins: Number of equal-width bins.

    Returns:
        PSI score (non-negative float).
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Bin boundaries from combined range
    combined_min = min(expected.min(), actual.min()) - 1e-10
    combined_max = max(expected.max(), actual.max()) + 1e-10
    bins = np.linspace(combined_min, combined_max, n_bins + 1)

    eps = 1e-6
    expected_hist, _ = np.histogram(expected, bins=bins)
    actual_hist, _ = np.histogram(actual, bins=bins)

    expected_pct = (expected_hist / len(expected)) + eps
    actual_pct = (actual_hist / len(actual)) + eps

    psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return max(psi, 0.0)