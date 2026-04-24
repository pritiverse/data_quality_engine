"""
eda_engine.py — Automated EDA Engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder
import structlog

from data_ingestion import DatasetSchema

logger = structlog.get_logger(__name__)


@dataclass
class EDAReport:
    stats: dict
    correlations: dict
    mutual_info: dict
    quality_issues: dict


def generate_eda_report(df: pd.DataFrame, schema: DatasetSchema) -> EDAReport:
    """
    Compute robust statistical summary, relationships, and quality checks.
    """
    stats = {}
    for col in df.columns:
        series = df[col].dropna()
        if pd.api.types.is_numeric_dtype(series):
            stats[col] = {
                "mean": float(series.mean()),
                "median": float(series.median()),
                "variance": float(series.var()),
                "skewness": float(series.skew()),
                "kurtosis": float(series.kurt()),
                "missing_pct": float(df[col].isna().mean())
            }

    numeric_cols = [c for c, d in schema.dtypes.items() if d.startswith("numeric")]
    correlations = df[numeric_cols].corr().to_dict() if len(numeric_cols) > 1 else {}

    mutual_info = {}
    target = schema.target_column
    if target and target in df.columns and len(df) > 10:
        is_clf = schema.dtypes.get(target) in ("categorical-low", "categorical-high")
        feature_cols = [c for c in numeric_cols if c != target]
        
        if feature_cols:
            X = df[feature_cols].fillna(df[feature_cols].median())
            y = df[target]
            valid_idx = y.notna()
            
            if valid_idx.sum() > 10:
                X_valid = X[valid_idx]
                y_valid = y[valid_idx]
                
                if is_clf:
                    y_valid = LabelEncoder().fit_transform(y_valid.astype(str))
                    mi = mutual_info_classif(X_valid, y_valid, random_state=42)
                else:
                    mi = mutual_info_regression(X_valid, y_valid, random_state=42)
                
                mutual_info = {c: float(m) for c, m in zip(feature_cols, mi)}

    quality_issues = {
        "duplicates": int(df.duplicated().sum()),
        "constant_columns": [c for c in df.columns if df[c].nunique() <= 1]
    }

    return EDAReport(stats=stats, correlations=correlations, mutual_info=mutual_info, quality_issues=quality_issues)