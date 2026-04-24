"""
cost_model.py — Cost-aware scoring adjustment.

Penalizes computationally expensive models so that simpler methods
are preferred when confidence scores are highly similar.
"""

from __future__ import annotations

from utils import RepairCandidate

# Base computational costs [0, 1]
METHOD_COSTS: dict[str, float] = {
    "mean": 0.01,
    "median": 0.01,
    "mode": 0.01,
    "ffill": 0.02,
    "bfill": 0.02,
    "rf_regressor": 0.80,
    "rf_classifier": 0.80,
    "graph_propagation": 0.40,
}


def apply_cost_penalties(
    candidates: list[RepairCandidate],
    lambda_cost: float = 0.1
) -> list[RepairCandidate]:
    """
    Subtract a scaled cost penalty from the confidence score of each candidate.
    """
    for candidate in candidates:
        cost = METHOD_COSTS.get(candidate.method, 0.5)
        penalty = lambda_cost * cost
        adjusted_score = max(0.0, candidate.confidence_score - penalty)
        candidate.confidence_score = round(adjusted_score, 4)
        
    return candidates