from __future__ import annotations
import pandas as pd
import numpy as np

def detect_leakage(df: pd.DataFrame, target_col: str) -> list[dict]:
    """
    Detects data leakage issues such as highly correlated targets and duplicates.
    """
    report = []
    if not target_col or target_col not in df.columns:
        return report
    
    # 1. Target leakage (High Correlation)
    if pd.api.types.is_numeric_dtype(df[target_col]):
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if col == target_col: continue
            corr = df[col].corr(df[target_col])
            if abs(corr) > 0.9:
                report.append({
                    "feature": col, "type": "target_leakage", "severity": "high", "reason": f"correlation {corr:.2f}"
                })
    
    # 2. Duplicate Leakage
    dupes = df.duplicated().sum()
    if dupes > 0:
        report.append({
            "feature": "dataset", "type": "duplicate_leakage", "severity": "medium", "reason": f"{dupes} identical rows found"
        })
        
    return report