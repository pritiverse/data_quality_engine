"""
data_profiler.py — Per-column statistical profiling.

Produces a QualityProfile for each column, including semantic type
classification, distribution statistics, and missing value counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog

from utils import QualityProfile, classify_column_type

logger = structlog.get_logger(__name__)


def profile_dataframe(df: pd.DataFrame) -> list[QualityProfile]:
    """
    Profile every column in the DataFrame.

    Args:
        df: Input DataFrame (any mix of numeric, categorical, temporal columns).

    Returns:
        List of QualityProfile — one per column.

    Raises:
        ValueError: If the input DataFrame is empty.
    """
    if df.empty:
        raise ValueError("Cannot profile an empty DataFrame.")

    profiles: list[QualityProfile] = []
    n_rows = len(df)

    for col in df.columns:
        log = logger.bind(column=col)
        series = df[col]
        dtype = classify_column_type(series)
        missing_count = int(series.isna().sum())
        missing_pct = missing_count / n_rows
        unique_count = int(series.nunique())
        non_null = series.dropna()
        stats = _compute_stats(non_null, dtype)
        sample_values = non_null.head(5).tolist()

        profile = QualityProfile(
            column=col,
            dtype=dtype,
            missing_pct=round(missing_pct, 6),
            missing_count=missing_count,
            unique_count=unique_count,
            total_count=n_rows,
            stats=stats,
            sample_values=sample_values,
        )
        profiles.append(profile)
        log.debug(
            "profiled column",
            dtype=dtype,
            missing_pct=round(missing_pct, 4),
            unique_count=unique_count,
        )

    logger.info("profiling complete", n_columns=len(profiles), n_rows=n_rows)
    return profiles


def _compute_stats(non_null: pd.Series, dtype: str) -> dict:
    """
    Compute distribution statistics appropriate for the column type.

    Args:
        non_null: Series with NaN values already dropped.
        dtype: Semantic column type string.

    Returns:
        Dictionary of statistics.
    """
    stats: dict = {}

    if dtype in ("numeric-continuous", "numeric-discrete"):
        if len(non_null) == 0:
            return {}
        stats["mean"] = float(non_null.mean())
        stats["std"] = float(non_null.std())
        stats["min"] = float(non_null.min())
        stats["max"] = float(non_null.max())
        stats["q25"] = float(non_null.quantile(0.25))
        stats["median"] = float(non_null.quantile(0.50))
        stats["q75"] = float(non_null.quantile(0.75))
        stats["iqr"] = stats["q75"] - stats["q25"]
        stats["skewness"] = float(non_null.skew()) if len(non_null) > 2 else 0.0
        stats["kurtosis"] = float(non_null.kurt()) if len(non_null) > 3 else 0.0

    elif dtype in ("categorical-low", "categorical-high"):
        if len(non_null) == 0:
            return {}
        value_counts = non_null.value_counts(normalize=True)
        stats["mode"] = non_null.mode().iloc[0] if len(non_null) > 0 else None
        stats["mode_freq"] = float(value_counts.iloc[0]) if len(value_counts) > 0 else 0.0
        # Shannon entropy
        probs = value_counts.values
        stats["entropy"] = float(-np.sum(probs * np.log2(probs + 1e-10)))
        stats["top_values"] = value_counts.head(5).to_dict()

    elif dtype == "temporal":
        try:
            parsed = pd.to_datetime(non_null, infer_datetime_format=True, errors="coerce").dropna()
            if len(parsed) > 0:
                stats["min_date"] = str(parsed.min())
                stats["max_date"] = str(parsed.max())
                stats["range_days"] = int((parsed.max() - parsed.min()).days)
        except Exception:
            pass

    return stats


def profiles_to_dict(profiles: list[QualityProfile]) -> dict[str, QualityProfile]:
    """
    Convert a list of QualityProfiles to a column-keyed dict for fast lookup.

    Args:
        profiles: List of QualityProfile objects.

    Returns:
        Dict mapping column name → QualityProfile.
    """
    return {p.column: p for p in profiles}