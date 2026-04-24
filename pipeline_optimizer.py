"""
pipeline_optimizer.py — Selects best pipeline based on performance/variance.
"""

from __future__ import annotations

import structlog

from evaluation_engine import PipelineEvaluation

logger = structlog.get_logger(__name__)


def optimize_pipelines(evaluations: list[PipelineEvaluation]) -> PipelineEvaluation:
    """
    Selects the best pipeline factoring in validation score and stability.
    """
    if not evaluations:
        raise ValueError("No evaluations provided to optimize.")
        
    # Score: Mean Score - (1.5 * Standard Deviation) to penalize instability
    best = max(evaluations, key=lambda e: e.metrics["mean_cv_score"] - (1.5 * e.metrics["std_cv_score"]))
    logger.info("pipeline optimized", best_pipeline=best.pipeline_id, score=best.metrics["mean_cv_score"])
    return best