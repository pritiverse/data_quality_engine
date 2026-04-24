"""
constraint_engine.py — Validation of generated repairs against constraints.
"""

from __future__ import annotations

import structlog
from utils import QualityProfile, RepairCandidate

logger = structlog.get_logger(__name__)


def validate_candidate_constraints(
    candidate: RepairCandidate,
    profile: QualityProfile
) -> bool:
    """
    Validate that a candidate's repaired values satisfy basic schema constraints
    (e.g., min/max bounds for numeric data).
    """
    if profile.dtype not in ("numeric-continuous", "numeric-discrete"):
        return True
        
    min_val = profile.stats.get("min", float("-inf"))
    max_val = profile.stats.get("max", float("inf"))
    
    for idx, val in candidate.repaired_values.items():
        try:
            num_val = float(val)
            if not (min_val <= num_val <= max_val):
                logger.debug("constraint violated", column=candidate.column, index=idx, value=num_val)
                return False
        except (ValueError, TypeError):
            return False
            
    return True