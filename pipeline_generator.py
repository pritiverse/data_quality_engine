"""
pipeline_generator.py — Generates multiple sklearn Pipelines variations.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

from data_ingestion import DatasetSchema
from preprocessing_recommender import PreprocessingAction


def generate_pipelines(actions: list[PreprocessingAction], schema: DatasetSchema, model_context: dict | None = None) -> list[Pipeline]:
    """
    Generate 3 distinct Pipeline variations for evaluation aware of model context.
    """
    if model_context is None:
        model_context = {"needs_scaling": True, "prefers_encoding": "onehot"}
        
    target = schema.target_column
    feature_cols = [c for c in schema.columns if c != target]
    
    num_cols = [c for c in feature_cols if schema.dtypes[c].startswith("numeric")]
    cat_cols = [c for c in feature_cols if schema.dtypes[c].startswith("categorical")]
    
    pipelines = []
    
    # Variation 1: Mean Impute + Standard Scaler + Target/OneHot
    num_t1_steps = [('imputer', SimpleImputer(strategy='mean'))]
    if model_context.get("needs_scaling", True): num_t1_steps.append(('scaler', StandardScaler()))
    enc_t1 = TargetEncoder() if model_context.get("prefers_encoding") == "target" else OneHotEncoder(handle_unknown='ignore')
    
    num_t1 = Pipeline(num_t1_steps)
    cat_t1 = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', enc_t1)])
    
    preprocessor1 = ColumnTransformer([
        ('num', num_t1, num_cols),
        ('cat', cat_t1, cat_cols)
    ])
    pipelines.append(Pipeline([('preprocessor', preprocessor1)]))
    
    # Variation 2: Median Impute + Robust Scaler + OneHot
    num_t2_steps = [('imputer', SimpleImputer(strategy='median'))]
    if model_context.get("needs_scaling", True): num_t2_steps.append(('scaler', RobustScaler()))
    
    num_t2 = Pipeline(num_t2_steps)
    cat_t2 = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])
    
    preprocessor2 = ColumnTransformer([
        ('num', num_t2, num_cols),
        ('cat', cat_t2, cat_cols)
    ])
    pipelines.append(Pipeline([('preprocessor', preprocessor2)]))
    
    # Variation 3: Most Frequent Impute + MinMax Scaler + Target
    num_t3_steps = [('imputer', SimpleImputer(strategy='most_frequent'))]
    if model_context.get("needs_scaling", True): num_t3_steps.append(('scaler', MinMaxScaler()))
    
    num_t3 = Pipeline(num_t3_steps)
    cat_t3 = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', TargetEncoder())])
    
    preprocessor3 = ColumnTransformer([
        ('num', num_t3, num_cols),
        ('cat', cat_t3, cat_cols)
    ])
    pipelines.append(Pipeline([('preprocessor', preprocessor3)]))
    
    return pipelines