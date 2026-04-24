"""
preprocessing_recommender.py — Context-Aware Preprocessing Recommendation Engine.

Rules:
  1. Identifier detection → drop
  2. Constant columns → drop
  3. Missing values → impute
  4. Outliers → remove / clip / ignore based on percentage
  5. Scaling → only when ranges differ significantly
  6. Encoding → for categorical columns
  7. Skewness → log transform when highly skewed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import structlog

from eda_engine import EDAReport
from utils import QualityProfile, AnomalyReport

logger = structlog.get_logger(__name__)


@dataclass
class PreprocessingAction:
    column: str
    action: str          # drop | keep | impute | scale | encode | transform | clip_outliers | remove_outliers
    parameters: dict[str, Any]
    reason: str


def _is_identifier_column(profile: QualityProfile) -> bool:
    """
    Detect if a column is an identifier (ID column).
    Heuristics:
      - unique_count == total_count (all values unique)
      - OR column name contains common ID patterns
    """
    if profile.unique_count == profile.total_count and profile.total_count > 10:
        return True
    id_patterns = ("id", "ID", "Id", "_id", "-id", "key", "KEY", "uuid", "UUID",
                   "index", "INDEX", "serial", "SERIAL", "number", "num")
    col_lower = profile.column.lower()
    for pat in id_patterns:
        if pat.lower() in col_lower:
            # Additional check: if mostly unique, treat as ID
            if profile.unique_count >= profile.total_count * 0.95:
                return True
    return False


def compute_outlier_pct(n_outliers: int, total_rows: int) -> float:
    return n_outliers / max(total_rows, 1)


def _should_scale(profile: QualityProfile, all_profiles: list[QualityProfile]) -> bool:
    """
    Smart scaling decision.
    Only recommend scaling if the feature's range differs significantly
    from other numeric features (>10x difference in magnitude).
    """
    if profile.dtype not in ("numeric-continuous", "numeric-discrete"):
        return False
    my_range = profile.stats.get("max", 1.0) - profile.stats.get("min", 0.0)
    if my_range <= 0:
        return False
    for other in all_profiles:
        if other.column == profile.column:
            continue
        if other.dtype not in ("numeric-continuous", "numeric-discrete"):
            continue
        other_range = other.stats.get("max", 1.0) - other.stats.get("min", 0.0)
        if other_range > 0:
            ratio = max(my_range, other_range) / min(my_range, other_range)
            if ratio > 10:
                return True
    return False


def _outlier_action(outlier_pct: float) -> tuple[str, str]:
    """
    Decide outlier handling strategy based on percentage.
    Returns (action, reason). Defaults to robust clipping (Winsorization).
    """
    if outlier_pct < 0.05:
        return "clip_outliers", f"Sparse outliers ({outlier_pct*100:.1f}%) — safely clip (Winsorize)"
    elif outlier_pct < 0.15:
        return "clip_outliers", f"Moderate outliers ({outlier_pct*100:.1f}%) — recommend clipping (Winsorize)"
    else:
        return "keep", f"High outlier rate ({outlier_pct*100:.1f}%) — likely natural variation, keep"


def recommend_preprocessing(
    eda: EDAReport,
    profiles: list[QualityProfile],
    anomaly_reports: list[AnomalyReport] | None = None,
    model_context: dict | None = None,
) -> list[PreprocessingAction]:
    """
    Context-aware rule-based engine for preprocessing recommendations.

    Args:
        eda: EDA report with stats and quality issues.
        profiles: List of QualityProfile per column.
        anomaly_reports: Optional anomaly reports for outlier-aware recommendations.
        model_context: Injected context dict from model registry.

    Returns:
        List of PreprocessingAction with context-aware reasoning.
    """
    actions: list[PreprocessingAction] = []
    profile_map = {p.column: p for p in profiles}
    model_requires_scaling = model_context.get("needs_scaling", True) if model_context else True

    # Build outlier info from anomaly reports
    outlier_info: dict[str, dict] = {}
    if anomaly_reports:
        for report in anomaly_reports:
            if report.issue_type in ("outlier_iqr", "outlier_zscore"):
                col = report.column
                n_outliers = report.context_stats.get("n_outliers", len(report.affected_indices))
                pct = compute_outlier_pct(n_outliers, profile_map.get(col, profiles[0]).total_count)
                if col not in outlier_info or pct > outlier_info[col].get("pct", 0):
                    outlier_info[col] = {"pct": pct, "n_outliers": n_outliers, "report": report}

    for profile in profiles:
        col = profile.column
        stats = eda.stats.get(col, {})

        # ── Rule 1: Identifier columns ───────────────────────────────
        if _is_identifier_column(profile):
            actions.append(PreprocessingAction(
                col, "drop", {},
                f"Identifier column ({profile.unique_count}/{profile.total_count} unique values) — no predictive value"
            ))
            continue

        # ── Rule 2: Constant columns ─────────────────────────────────
        if col in eda.quality_issues.get("constant_columns", []):
            actions.append(PreprocessingAction(col, "drop", {}, "Zero variance — constant column"))
            continue

        # ── Rule 3: Missing values ───────────────────────────────────
        if profile.missing_pct > 0.0:
            actions.append(PreprocessingAction(
                col, "impute", {},
                f"Missing values detected ({profile.missing_pct*100:.2f}%)"
            ))

        # ── Rule 4: Outlier handling ─────────────────────────────────
        if col in outlier_info:
            action, reason = _outlier_action(outlier_info[col]["pct"])
            if action != "keep":
                actions.append(PreprocessingAction(
                    col, action,
                    {"n_outliers": outlier_info[col]["n_outliers"], "pct": outlier_info[col]["pct"]},
                    reason
                ))
            else:
                # Still note the decision to keep
                actions.append(PreprocessingAction(col, "keep", {}, reason))

        # ── Rule 5: Numeric features ─────────────────────────────────
        if profile.dtype in ("numeric-continuous", "numeric-discrete"):
            # Skewness transform
            skew = stats.get("skewness", 0.0)
            if abs(skew) > 1.5:
                actions.append(PreprocessingAction(
                    col, "transform", {"method": "log"},
                    f"Highly skewed distribution (skewness={skew:.2f}) — log transform recommended"
                ))

            # Strict conditional scaling based on Model Context rules (no unconditional scaling)
            recommend_scaling = model_requires_scaling and _should_scale(profile, profiles)
            if recommend_scaling:
                actions.append(PreprocessingAction(
                    col, "scale", {},
                    f"Range differs significantly — scaling strictly required for selected model architecture"
                ))

        # ── Rule 6: Categorical encoding ─────────────────────────────
        elif profile.dtype == "categorical-high":
            actions.append(PreprocessingAction(
                col, "encode", {"method": "target"},
                f"High cardinality ({profile.unique_count} unique values) — target encoding recommended"
            ))
        elif profile.dtype == "categorical-low":
            actions.append(PreprocessingAction(
                col, "encode", {"method": "onehot"},
                f"Low cardinality ({profile.unique_count} unique values) — one-hot encoding"
            ))

    logger.info("preprocessing recommendations generated", n_actions=len(actions))
    return actions
