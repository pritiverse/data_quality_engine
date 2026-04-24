"""
evaluation_engine.py — Cross-Validation and Metrics Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from joblib import Parallel, delayed
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class PipelineEvaluation:
    pipeline_id: str
    metrics: dict[str, float]


def evaluate_pipeline(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, task: str, pipeline_id: str) -> PipelineEvaluation:
    """
    Evaluate a single pipeline via CV. Dominant CV performance overrides rules.
    """
    is_clf = task == "classification"
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if is_clf else KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = "f1_weighted" if is_clf else "neg_mean_squared_error"
    
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring, error_score='raise')
    mean_score = float(scores.mean())
    std_score = float(scores.std())
    
    return PipelineEvaluation(
        pipeline_id=pipeline_id,
        metrics={"mean_cv_score": mean_score, "std_cv_score": std_score, "reward_score": mean_score - std_score}
    )

def evaluate_pipelines(pipelines: list[Pipeline], X: pd.DataFrame, y: pd.Series, task: str) -> list[PipelineEvaluation]:
    """
    Parallel pipeline evaluation guaranteeing zero leakage.
    """
    full_pipelines = []
    for p in pipelines:
        model = RandomForestClassifier(random_state=42) if task == "classification" else RandomForestRegressor(random_state=42)
        full_pipelines.append(Pipeline([('preprocessor', p.named_steps['preprocessor']), ('model', model)]))

    evaluations = Parallel(n_jobs=-1)(
        delayed(evaluate_pipeline)(pipe, X, y, task, f"Pipeline_Variation_{idx+1}")
        for idx, pipe in enumerate(full_pipelines)
    )
    
    logger.info("pipeline evaluation complete", n_pipelines=len(pipelines))
    return evaluations