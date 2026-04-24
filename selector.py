"""
selector.py — Static repair selector (baseline).

Selects the RepairCandidate with the highest confidence_score.
Used only as a benchmark against the adaptive UCB bandit selector.
"""

from __future__ import annotations

import structlog

from utils import AnomalyReport, QualityProfile, RepairCandidate

logger = structlog.get_logger(__name__)


def select_best_candidate(
    candidates: list[RepairCandidate],
    profile: QualityProfile | None = None,
    anomaly: AnomalyReport | None = None,
) -> RepairCandidate | None:
    """
    Select the RepairCandidate with the highest confidence_score.

    Only considers candidates marked is_eligible=True.

    Args:
        candidates: List of scored RepairCandidates for a single column.
        profile: Unused in static selector (accepted for API compatibility).
        anomaly: Unused in static selector.

    Returns:
        Best RepairCandidate, or None if no eligible candidates.
    """
    eligible = [c for c in candidates if c.is_eligible]
    if not eligible:
        logger.warning("no eligible candidates", n_total=len(candidates))
        return None

    best = max(eligible, key=lambda c: c.confidence_score)
    logger.info(
        "static selector chose candidate",
        column=best.column,
        method=best.method,
        confidence=best.confidence_score,
    )
    return best