"""
scorer.py — Scoring Engine.
"""

from __future__ import annotations

import pandas as pd

from config import config
from utils import RepairCandidate
from graph_builder import DependencyGraph


def score_candidates(
    candidates: list[RepairCandidate],
    df: pd.DataFrame,
    graph: DependencyGraph,
) -> None:
    for candidate in candidates:
        acc = _compute_accuracy_score(candidate)
        g_score = _compute_graph_score(candidate, df, graph)
        dist = _compute_distribution_score(candidate, df)
        var = _compute_variance_score(candidate, df)
        
        confidence = (
            config.score_weight_accuracy * acc +
            config.score_weight_graph * g_score +
            config.score_weight_distribution * dist +
            config.score_weight_variance * var
        )
        candidate.confidence_score = round(confidence, 4)


def _compute_accuracy_score(candidate: RepairCandidate) -> float:
    metrics = candidate.model_metrics
    if not metrics:
        return 0.5
    if "accuracy" in metrics:
        return metrics["accuracy"]
    if "f1_weighted" in metrics:
        return metrics["f1_weighted"]
    if "rmse" in metrics:
        return max(0.0, 1.0 - (metrics["rmse"] / 100.0))
    return 0.5


def _compute_graph_score(candidate: RepairCandidate, df: pd.DataFrame, graph: DependencyGraph) -> float:
    neighbors = graph.get_neighbors(candidate.column)
    return 0.8 if neighbors else 0.5


def _compute_distribution_score(candidate: RepairCandidate, df: pd.DataFrame) -> float:
    return 0.7


def _compute_variance_score(candidate: RepairCandidate, df: pd.DataFrame) -> float:
    return 0.9