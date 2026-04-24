"""
config.py — Centralised configuration for the Adaptive Autonomous Data Quality Engine.

All thresholds, hyperparameters, and path settings live here.
No magic numbers anywhere else in the codebase.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class ADQEConfig(BaseSettings):
    """
    Pydantic BaseSettings for the AADQE system.
    All values can be overridden via environment variables prefixed with ADQE_.
    Example: ADQE_IQR_MULTIPLIER=2.5
    """

    # ── Anomaly Detection ────────────────────────────────────────────────────
    iqr_multiplier: float = Field(default=1.5, description="Fence multiplier for IQR outlier detection")
    zscore_threshold: float = Field(default=3.0, description="Absolute Z-score threshold for outlier detection")
    missing_pct_threshold: float = Field(default=0.01, description="Min missing % to trigger missingness classification")

    # ── Graph Builder ────────────────────────────────────────────────────────
    correlation_threshold: float = Field(default=0.35, description="Min Pearson r to create a graph edge")
    mi_threshold: float = Field(default=0.1, description="Min mutual information score to create a graph edge")

    # ── ML Imputer ───────────────────────────────────────────────────────────
    min_sample_size: int = Field(default=30, description="Min non-null rows required to train an imputation model")
    rf_n_estimators_range: list = Field(default=[50, 100, 200], description="RF n_estimators search space")
    rf_max_depth_range: list = Field(default=[3, 5, 10, None], description="RF max_depth search space")
    rf_min_samples_leaf_range: list = Field(default=[1, 2, 5], description="RF min_samples_leaf search space")
    random_search_n_iter: int = Field(default=20, description="RandomizedSearchCV iterations")
    cv_folds: int = Field(default=5, description="Cross-validation folds")
    test_size: float = Field(default=0.2, description="Train/validation split ratio")
    random_state: int = Field(default=42, description="Global random seed")

    # ── Scorer Weights ───────────────────────────────────────────────────────
    score_weight_accuracy: float = Field(default=0.35, description="Weight for model accuracy axis in confidence score")
    score_weight_graph: float = Field(default=0.25, description="Weight for graph consistency axis")
    score_weight_distribution: float = Field(default=0.25, description="Weight for distribution similarity axis")
    score_weight_variance: float = Field(default=0.15, description="Weight for variance preservation axis")

    # ── UCB Bandit ───────────────────────────────────────────────────────────
    ucb_exploration_constant: float = Field(default=1.414, description="UCB1 exploration constant C (sqrt(2) default)")
    bandit_cold_start_pulls: int = Field(default=1, description="Virtual pull count assigned to unvisited arms")

    # ── Feedback & Drift ─────────────────────────────────────────────────────
    feedback_batch_size: int = Field(default=50, description="Events between PSI drift checks")
    psi_drift_threshold: float = Field(default=0.2, description="PSI threshold above which drift is flagged")
    psi_n_bins: int = Field(default=10, description="Number of bins for PSI computation")

    # ── Paths ────────────────────────────────────────────────────────────────
    model_output_dir: Path = Field(default=Path("models"), description="Directory for persisted joblib models")
    feedback_db_path: Path = Field(default=Path("feedback.db"), description="SQLite feedback store path")
    feedback_parquet_path: Path = Field(default=Path("feedback.parquet"), description="Parquet analytics sink path")
    registry_index_path: Path = Field(default=Path("models/registry.json"), description="Model registry JSON index")

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Log level: DEBUG | INFO | WARNING | ERROR")
    log_format: str = Field(default="human", description="Log format: 'human' or 'json'")

    model_config = {"env_prefix": "ADQE_", "protected_namespaces": ("settings_",)}


# Singleton — import this everywhere
config = ADQEConfig()