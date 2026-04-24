"""
explainability.py — Explain repair decisions.

Provides functions to break down confidence scores, show feature importances
from ML models, and display graph-based influences.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import config
from graph_builder import DependencyGraph
from scorer import (
    _compute_accuracy_score,
    _compute_distribution_score,
    _compute_graph_score,
    _compute_variance_score,
)
from utils import RepairCandidate


def explain_score_breakdown(
    candidate: RepairCandidate,
    df: pd.DataFrame,
    graph: DependencyGraph,
) -> dict[str, Any]:
    """
    Provide a detailed breakdown of a RepairCandidate's confidence score.

    Args:
        candidate: The scored RepairCandidate.
        df: The original DataFrame.
        graph: The DependencyGraph.

    Returns:
        A dictionary detailing the score components and their weights.
    """
    acc = _compute_accuracy_score(candidate)
    g_score = _compute_graph_score(candidate, df, graph)
    dist = _compute_distribution_score(candidate, df)
    var = _compute_variance_score(candidate, df)

    weighted_acc = config.score_weight_accuracy * acc
    weighted_graph = config.score_weight_graph * g_score
    weighted_dist = config.score_weight_distribution * dist
    weighted_var = config.score_weight_variance * var

    total_score = weighted_acc + weighted_graph + weighted_dist + weighted_var

    return {
        "column": candidate.column,
        "method": candidate.method,
        "final_confidence_score": round(total_score, 4),
        "breakdown": {
            "accuracy": {
                "score": round(acc, 4),
                "weight": config.score_weight_accuracy,
                "weighted_score": round(weighted_acc, 4),
            },
            "graph_consistency": {
                "score": round(g_score, 4),
                "weight": config.score_weight_graph,
                "weighted_score": round(weighted_graph, 4),
            },
            "distribution_similarity": {
                "score": round(dist, 4),
                "weight": config.score_weight_distribution,
                "weighted_score": round(weighted_dist, 4),
            },
            "variance_preservation": {
                "score": round(var, 4),
                "weight": config.score_weight_variance,
                "weighted_score": round(weighted_var, 4),
            },
        },
        "model_metrics": candidate.model_metrics,
    }


def explain_feature_importance(candidate: RepairCandidate) -> dict[str, float]:
    """
    Extract and return the feature importance from an ML-based RepairCandidate.

    Args:
        candidate: The RepairCandidate.

    Returns:
        A dictionary of feature importances, or an empty dict if not applicable.
    """
    return candidate.feature_importance


def explain_graph_influence(column: str, graph: DependencyGraph) -> dict[str, Any]:
    """Show which columns influence a given column in the dependency graph."""
    neighbors = graph.get_neighbors(column)
    return {
        "column": column,
        "influential_neighbors": {neighbor: weight for neighbor, weight in neighbors},
    }


def explain_preprocessing(actions: list[Any], df_before: pd.DataFrame, df_after: pd.DataFrame, metrics_impact: dict[str, str] | None = None) -> dict[str, Any]:
    """
    Explain why each preprocessing step was selected and distribution changes.
    """
    explained_actions = []
    for a in actions:
        impact = metrics_impact.get(a.column, "Impact evaluated via CV pipeline score") if metrics_impact else "Impact evaluated via CV pipeline score"
        explained_actions.append({"column": a.column, "action": a.action, "reason": a.reason, "impact": impact})
    return {
        "actions_taken": explained_actions,
        "schema_shape_shift": {"before": df_before.shape, "after": df_after.shape}
    }