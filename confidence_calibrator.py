"""
confidence_calibrator.py — Calibrate repair confidence scores.

Uses a Platt-scaling (sigmoid) approach to map raw confidence scores
to a well-calibrated probability space.
"""

from __future__ import annotations

import numpy as np
from utils import RepairCandidate


def calibrate_confidences(
    candidates: list[RepairCandidate],
    scale_factor: float = 5.0,
    offset: float = 2.5
) -> list[RepairCandidate]:
    """
    Apply Platt-like sigmoid scaling to candidate confidence scores.
    """
    for candidate in candidates:
        raw_score = candidate.confidence_score
        # Sigmoid calibration: 1 / (1 + exp(-A * x + B))
        calibrated_score = float(1.0 / (1.0 + np.exp(-scale_factor * raw_score + offset)))
        candidate.confidence_score = round(calibrated_score, 4)
    
    return candidates