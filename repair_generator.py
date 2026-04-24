from __future__ import annotations

import pandas as pd
from typing import Any

from utils import AnomalyReport, RepairCandidate
from graph_builder import DependencyGraph


def generate_repairs(
    df: pd.DataFrame,
    reports: list[AnomalyReport],
    graph: DependencyGraph,
) -> list[RepairCandidate]:
    candidates: list[RepairCandidate] = []

    for report in reports:
        if report.issue_type != "missing":
            continue

        col = report.column
        series = df[col]
        affected = report.affected_indices
        missingness = report.missingness_class

        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_mnar = missingness == "MNAR"

        if is_numeric:
            mean_val = float(series.mean())
            candidates.append(
                _build_candidate(col, "mean", affected, mean_val, not is_mnar)
            )
            median_val = float(series.median())
            candidates.append(
                _build_candidate(col, "median", affected, median_val, not is_mnar)
            )
        
        if not series.mode().empty:
            mode_val = series.mode().iloc[0]
            candidates.append(
                _build_candidate(col, "mode", affected, mode_val, not is_mnar)
            )

        ffill_vals = _get_fill_values(series, affected, method="ffill")
        candidates.append(
            _build_candidate_from_dict(col, "ffill", ffill_vals, True)
        )

        bfill_vals = _get_fill_values(series, affected, method="bfill")
        candidates.append(
            _build_candidate_from_dict(col, "bfill", bfill_vals, True)
        )

    return candidates


def _build_candidate(
    col: str, method: str, affected: list[int], value: Any, is_eligible: bool
) -> RepairCandidate:
    return RepairCandidate(
        column=col,
        method=method,
        repaired_values={idx: value for idx in affected},
        confidence_score=0.0,
        model_metrics={},
        feature_importance={},
        is_eligible=is_eligible,
    )


def _build_candidate_from_dict(
    col: str, method: str, repaired_values: dict[int, Any], is_eligible: bool
) -> RepairCandidate:
    return RepairCandidate(
        column=col,
        method=method,
        repaired_values=repaired_values,
        confidence_score=0.0,
        model_metrics={},
        feature_importance={},
        is_eligible=is_eligible,
    )


def _get_fill_values(
    series: pd.Series, affected: list[int], method: str
) -> dict[int, Any]:
    filled = series.ffill() if method == "ffill" else series.bfill()
    return {idx: filled.loc[idx] for idx in affected if pd.notna(filled.loc[idx])}