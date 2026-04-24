"""
automl_integration.py — AutoML integration.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
import structlog

logger = structlog.get_logger(__name__)


def tune_pipeline(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Perform hyperparameter tuning on the best chosen pipeline.
    """
    # We append a dummy model to tune if the pipeline only has preprocessing
    full_pipe = Pipeline([('preprocessor', pipeline.named_steps['preprocessor']), ('clf', RandomForestClassifier(random_state=42))])
    
    param_distributions = {
        'clf__n_estimators': [50, 100],
        'clf__max_depth': [3, 5, None]
    }
    
    search = RandomizedSearchCV(full_pipe, param_distributions, n_iter=3, cv=3, random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_