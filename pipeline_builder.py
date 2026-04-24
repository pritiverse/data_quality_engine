from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, FunctionTransformer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

def clip_outliers(X):
    X_df = pd.DataFrame(X)
    for col in X_df.columns:
        lower, upper = X_df[col].quantile(0.05), X_df[col].quantile(0.95)
        X_df[col] = X_df[col].clip(lower, upper)
    return X_df.values

def build_structured_pipelines(actions: list, num_cols: list[str], cat_cols: list[str], model_context: dict) -> list[dict]:
    """
    Convert column-level recommendations into full structured pipeline plans.
    Output format is a structured list representation.
    """
    plans = []
    base_steps = ["median_imputation"]
    
    # Step 1: Handling outliers via Clipping
    if any(a.action == "clip_outliers" for a in actions):
        base_steps.append("clip_outliers")
        
    # Step 2: Scaling
    if model_context.get("needs_scaling", True):
        plans.append({"name": "pipeline_1", "steps": base_steps + ["standard_scaler"]})
        plans.append({"name": "pipeline_2", "steps": base_steps + ["robust_scaler"]})
    else:
        plans.append({"name": "pipeline_1", "steps": base_steps + ["no_scaling"]})
        
    # Step 3: Encoding
    for plan in plans:
        encoding = model_context.get("prefers_encoding", "onehot")
        plan["steps"].append(f"{encoding}_encoding")
        
    return plans