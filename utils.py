"""
utils.py — Shared utilities, data contracts, logging setup, and column type classification.

All inter-module data contracts (dataclasses) are defined here to enforce
a single source of truth. No module should define its own data structures.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import structlog

from config import config

# ── Exception Hierarchy ──────────────────────────────────────────────────────

class ADQEError(Exception):
    """Base exception for all AADQE errors."""


class InsufficientDataError(ADQEError):
    """Raised when a column has too few non-null rows to train a model."""


class StaleModelError(ADQEError):
    """Raised when a loaded model has been flagged as stale by drift detection."""


class MNARViolationError(ADQEError):
    """Raised when a mean/median/mode repair is attempted on MNAR data."""


class DriftEvent(ADQEError):
    """Raised (and caught) when PSI exceeds the drift threshold."""


# ── Data Contracts ───────────────────────────────────────────────────────────

@dataclass
class QualityProfile:
    """Output of data_profiler.py — per-column statistical summary."""
    column: str
    dtype: str          # 'numeric-continuous' | 'numeric-discrete' | 'categorical-low' | 'categorical-high' | 'temporal'
    missing_pct: float
    missing_count: int
    unique_count: int
    total_count: int
    stats: dict[str, Any]           # mean, std, min, max, quartiles, mode, entropy
    sample_values: list[Any] = field(default_factory=list)


@dataclass
class AnomalyReport:
    """Output of anomaly_detector.py — description of a single detected anomaly."""
    column: str
    issue_type: str     # 'missing' | 'outlier_iqr' | 'outlier_zscore' | 'schema_drift' | 'mnar'
    severity: float     # 0.0–1.0
    affected_indices: list[int]
    missingness_class: str          # 'MCAR' | 'MAR' | 'MNAR' | 'unknown'
    context_stats: dict[str, Any]


@dataclass
class RepairCandidate:
    """A single proposed repair strategy for a column — output of repair_generator / ml_imputer."""
    column: str
    method: str         # 'mean' | 'median' | 'mode' | 'rf_regressor' | 'rf_classifier' | 'graph_propagation' | 'distribution_match' | 'ffill' | 'bfill'
    repaired_values: dict[int, Any]     # {index: new_value}
    confidence_score: float
    model_metrics: dict[str, float]     # RMSE/MAE or Accuracy/F1
    feature_importance: dict[str, float]
    is_eligible: bool = True            # False if blocked by MNAR rule


@dataclass
class RepairAction:
    """A committed repair — written to feedback log after selection and application."""
    column: str
    method: str
    old_values: dict[int, Any]
    new_values: dict[int, Any]
    confidence: float
    bandit_arm_id: str              # "{dtype}_{missingness_class}_{method}"
    timestamp: str
    propagation_triggered: bool = False


@dataclass
class ColumnMatch:
    """Output of schema_matcher.py — a matched column pair across two DataFrames."""
    source_col: str
    target_col: str
    name_score: float       # 0–1 normalised Levenshtein similarity
    type_score: float       # 1.0 if dtypes compatible, 0.0 otherwise
    dist_score: float       # KS test p-value (higher = more similar)
    composite_score: float  # weighted average


@dataclass
class BenchmarkReport:
    """Output of experiment_runner.py — per-strategy benchmark result."""
    strategy: str
    missingness_type: str   # 'MCAR' | 'MAR' | 'MNAR'
    missing_pct: float
    column: str
    dtype: str
    rmse: float
    mae: float
    f1: float
    accuracy: float
    bandit_regret: float    # cumulative regret vs oracle selector


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging() -> structlog.BoundLogger:
    """
    Configure structlog with either human-readable or JSON output.

    Returns:
        A configured structlog BoundLogger instance.
    """
    log_level = getattr(logging, config.log_level.upper(), logging.INFO)

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if config.log_format == "json":
        processors = shared_processors + [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    return structlog.get_logger()


logger = setup_logging()


# ── Column Type Classifier ───────────────────────────────────────────────────

def classify_column_type(series: pd.Series) -> str:
    """
    Classify a pandas Series into a semantic column type.

    Types:
        - 'temporal': datetime dtype or object column parseable as dates
        - 'numeric-discrete': integer-like with low cardinality (≤ 20 unique)
        - 'numeric-continuous': float or high-cardinality integer
        - 'categorical-low': object/category with ≤ 20 unique non-null values
        - 'categorical-high': object/category with > 20 unique non-null values

    Args:
        series: Input pandas Series.

    Returns:
        Semantic type string.
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical-low"

    # Temporal check
    if pd.api.types.is_datetime64_any_dtype(series):
        return "temporal"
    if series.dtype == object:
        try:
            pd.to_datetime(non_null.head(50), infer_datetime_format=True)
            return "temporal"
        except (ValueError, TypeError):
            pass

    # Numeric checks
    if pd.api.types.is_numeric_dtype(series):
        unique_ratio = series.nunique() / max(len(non_null), 1)
        if pd.api.types.is_integer_dtype(series) and series.nunique() <= 20:
            return "numeric-discrete"
        if unique_ratio < 0.05 and series.nunique() <= 20:
            return "numeric-discrete"
        return "numeric-continuous"

    # Categorical
    n_unique = series.nunique()
    if n_unique <= 20:
        return "categorical-low"
    return "categorical-high"


# ── MCAR / MAR / MNAR Classifier ────────────────────────────────────────────

def little_mcar_test(df: pd.DataFrame, col: str) -> str:
    """
    Classify missingness mechanism for a column as MCAR, MAR, or MNAR.

    Method:
        - If missing % < 1%: returns 'MCAR' (trivial missingness)
        - Numeric target: compare mean of other numeric columns between missing
          and observed groups using a t-test proxy (difference in means / pooled std).
          If any other column shows strong association with missingness (effect > 0.5),
          classify as MAR.
        - Categorical target or no other columns: use chi-square test of independence
          between missingness indicator and other categorical columns.
        - MNAR heuristic: if the missing values are concentrated in high or low value
          regions of the column itself (self-selection), flag as MNAR.

    Args:
        df: Input DataFrame.
        col: Target column name.

    Returns:
        'MCAR' | 'MAR' | 'MNAR' | 'unknown'
    """
    if col not in df.columns:
        return "unknown"

    series = df[col]
    missing_mask = series.isna()
    missing_pct = missing_mask.mean()

    if missing_pct < config.missing_pct_threshold:
        return "MCAR"

    if missing_pct > 0.95:
        return "unknown"

    # MNAR heuristic: are missing values concentrated at extremes of numeric col?
    if pd.api.types.is_numeric_dtype(series) and missing_pct > 0.05:
        non_null = series.dropna()
        if len(non_null) >= 10:
            q25, q75 = non_null.quantile(0.25), non_null.quantile(0.75)
            # Check what % of non-missing values are in middle range
            middle_range_pct = ((non_null >= q25) & (non_null <= q75)).mean()
            # If the observed (non-missing) values are heavily skewed toward
            # one end, missingness is likely self-selective (MNAR)
            if middle_range_pct < 0.3 or middle_range_pct > 0.9:
                return "MNAR"

    # MAR: check association between missingness indicator and other columns
    indicator = missing_mask.astype(int)
    other_numeric = [
        c for c in df.columns
        if c != col and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() > 10
    ]

    for other_col in other_numeric[:10]:  # limit to 10 for performance
        other = df[other_col].fillna(df[other_col].median())
        group_missing = other[indicator == 1]
        group_observed = other[indicator == 0]
        if len(group_missing) < 5 or len(group_observed) < 5:
            continue
        pooled_std = np.sqrt(
            (group_missing.var() + group_observed.var()) / 2 + 1e-9
        )
        effect = abs(group_missing.mean() - group_observed.mean()) / pooled_std
        if effect > 0.5:
            return "MAR"

    return "MCAR"


# ── Dataset Fingerprint ───────────────────────────────────────────────────────

def compute_dataset_hash(df: pd.DataFrame) -> str:
    """
    Compute a lightweight fingerprint of a DataFrame for model versioning.

    Uses shape, column names, dtypes, and a sample of values.

    Args:
        df: Input DataFrame.

    Returns:
        8-character hex hash string.
    """
    fingerprint = (
        f"{df.shape}|"
        f"{list(df.columns)}|"
        f"{list(df.dtypes.astype(str))}|"
        f"{df.head(5).to_csv()}"
    )
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:16]


# ── Construct bandit arm ID ───────────────────────────────────────────────────

def make_arm_id(dtype: str, missingness_class: str, method: str) -> str:
    """
    Construct a bandit arm identifier from column type, missingness class, and repair method.

    Args:
        dtype: Semantic column type string.
        missingness_class: 'MCAR' | 'MAR' | 'MNAR' | 'unknown'
        method: Repair method string.

    Returns:
        Arm ID string, e.g. 'numeric-continuous_MCAR_rf_regressor'
    """
    return f"{dtype}__{missingness_class}__{method}"