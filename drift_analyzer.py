"""
drift_analyzer.py — Analyze column-level semantic drift.
"""

from __future__ import annotations

import pandas as pd

from utils import QualityProfile


def analyze_column_drift(
    old_profile: QualityProfile,
    new_profile: QualityProfile
) -> float:
    """
    Compute a drift magnitude score between two profiles of the same column.
    Uses standardized mean difference for numeric columns and variation
    in entropy for categoricals.
    """
    if old_profile.dtype != new_profile.dtype:
        return 1.0  # Complete semantic drift
        
    if old_profile.dtype in ("numeric-continuous", "numeric-discrete"):
        old_mean = old_profile.stats.get("mean", 0.0)
        new_mean = new_profile.stats.get("mean", 0.0)
        old_std = old_profile.stats.get("std", 1.0)
        
        if old_std > 0:
            return min(abs(new_mean - old_mean) / old_std, 1.0)
            
    elif old_profile.dtype in ("categorical-low", "categorical-high"):
        old_ent = old_profile.stats.get("entropy", 0.0)
        new_ent = new_profile.stats.get("entropy", 0.0)
        return min(abs(new_ent - old_ent) / max(old_ent, 1e-5), 1.0)
        
    return 0.0


def detect_preprocessing_shift(df_before: pd.DataFrame, df_after: pd.DataFrame) -> dict[str, float]:
    """
    Detect distribution shift strictly caused by preprocessing.
    """
    shifts = {}
    for col in df_before.columns:
        if col in df_after.columns and pd.api.types.is_numeric_dtype(df_before[col]):
            before_std = df_before[col].std()
            if before_std > 0:
                shift = abs(df_after[col].mean() - df_before[col].mean()) / before_std
                shifts[col] = float(shift)
    return shifts