from __future__ import annotations
import hashlib
import json
import pandas as pd
import numpy as np

def generate_detailed_fingerprint(df: pd.DataFrame) -> dict:
    """Generates detailed cryptographic hash describing structural + statistical makeup."""
    num_cols = df.select_dtypes(include=[np.number])
    
    fingerprint = {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "missing_ratio": float(df.isna().mean().mean()),
        "avg_skewness": float(num_cols.skew().mean()) if not num_cols.empty else 0.0,
        "feature_entropy": float(df.nunique().mean())
    }
    
    hash_val = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    return {"hash": hash_val, "metrics": fingerprint}