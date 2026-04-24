"""
leakage_guard.py — Enforces strict split before any transformations.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from data_ingestion import DatasetSchema


def split_and_validate(df: pd.DataFrame, schema: DatasetSchema) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Ensure dataset is split BEFORE any preprocessing to prevent leakage.
    """
    if not schema.target_column or schema.target_column not in df.columns:
        raise ValueError("Valid target column required for leakage guard splitting.")
        
    # Ensure we drop rows where the target itself is missing to prevent downstream training errors
    valid_df = df.dropna(subset=[schema.target_column])
    X = valid_df.drop(columns=[schema.target_column])
    y = valid_df[schema.target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)