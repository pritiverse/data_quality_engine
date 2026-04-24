"""
anomaly_detector.py — Detect missing values, IQR outliers, Z-score outliers, and schema drift.

Every detected anomaly is returned as an AnomalyReport with a missingness class
assigned via little_mcar_test from utils.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog

from config import config
from utils import AnomalyReport, QualityProfile, little_mcar_test

logger = structlog.get_logger(__name__)


def detect_anomalies(
    df: pd.DataFrame,
    profiles: list[QualityProfile],
    reference_df: pd.DataFrame | None = None,
) -> list[AnomalyReport]:
    """
    Run all anomaly detectors on the DataFrame.

    Detectors:
        - Missing value detection (all column types)
        - IQR outlier detection (numeric columns)
        - Z-score outlier detection (numeric columns)
        - Schema drift detection (if reference_df provided)

    Args:
        df: Input DataFrame to inspect.
        profiles: QualityProfile list from data_profiler.
        reference_df: Optional reference DataFrame for schema drift comparison.

    Returns:
        List of AnomalyReport — may be empty if no issues found.
    """
    reports: list[AnomalyReport] = []
    profile_map = {p.column: p for p in profiles}

    for col in df.columns:
        profile = profile_map.get(col)
        if profile is None:
            continue

        log = logger.bind(column=col, dtype=profile.dtype)

        # ── Missing values ────────────────────────────────────────────────
        if profile.missing_count > 0:
            missingness_class = little_mcar_test(df, col)
            severity = min(profile.missing_pct * 2, 1.0)  # 50% missing → severity 1.0
            affected = df.index[df[col].isna()].tolist()

            report = AnomalyReport(
                column=col,
                issue_type="missing",
                severity=round(severity, 4),
                affected_indices=affected,
                missingness_class=missingness_class,
                context_stats={
                    "missing_count": profile.missing_count,
                    "missing_pct": profile.missing_pct,
                    "missingness_class": missingness_class,
                },
            )
            reports.append(report)
            log.debug(
                "missing values detected",
                count=profile.missing_count,
                pct=profile.missing_pct,
                class_=missingness_class,
            )

        # ── IQR outlier detection (numeric only) ──────────────────────────
        if profile.dtype in ("numeric-continuous", "numeric-discrete"):
            iqr_reports = _detect_iqr_outliers(df, col, profile)
            if iqr_reports:
                reports.extend(iqr_reports)
                log.debug("IQR outliers detected", count=len(iqr_reports[0].affected_indices))

            zscore_reports = _detect_zscore_outliers(df, col, profile)
            if zscore_reports:
                reports.extend(zscore_reports)
                log.debug("Z-score outliers detected", count=len(zscore_reports[0].affected_indices))

    # ── Schema drift (optional) ───────────────────────────────────────────
    if reference_df is not None:
        drift_reports = _detect_schema_drift(df, reference_df)
        reports.extend(drift_reports)

    logger.info("anomaly detection complete", n_reports=len(reports))
    return reports


def _detect_iqr_outliers(
    df: pd.DataFrame,
    col: str,
    profile: QualityProfile,
) -> list[AnomalyReport]:
    """
    Detect outliers using the IQR fence method.

    Fence: [Q1 - k*IQR, Q3 + k*IQR] where k = config.iqr_multiplier.

    Args:
        df: Input DataFrame.
        col: Column name.
        profile: Pre-computed QualityProfile for the column.

    Returns:
        List with one AnomalyReport if outliers found, else empty list.
    """
    series = df[col].dropna()
    if len(series) < 4:
        return []

    q25 = profile.stats.get("q25", series.quantile(0.25))
    q75 = profile.stats.get("q75", series.quantile(0.75))
    iqr = q75 - q25

    if iqr == 0:
        return []

    lower = q25 - config.iqr_multiplier * iqr
    upper = q75 + config.iqr_multiplier * iqr

    outlier_mask = (df[col] < lower) | (df[col] > upper)
    affected = df.index[outlier_mask & df[col].notna()].tolist()

    if not affected:
        return []

    severity = min(len(affected) / max(len(series), 1) * 5, 1.0)

    return [AnomalyReport(
        column=col,
        issue_type="outlier_iqr",
        severity=round(severity, 4),
        affected_indices=affected,
        missingness_class="unknown",
        context_stats={
            "lower_fence": lower,
            "upper_fence": upper,
            "n_outliers": len(affected),
            "iqr": iqr,
        },
    )]


def _detect_zscore_outliers(
    df: pd.DataFrame,
    col: str,
    profile: QualityProfile,
) -> list[AnomalyReport]:
    """
    Detect outliers using Z-score method.

    Flags values where |z| > config.zscore_threshold.

    Args:
        df: Input DataFrame.
        col: Column name.
        profile: Pre-computed QualityProfile for the column.

    Returns:
        List with one AnomalyReport if outliers found, else empty list.
    """
    series = df[col].dropna()
    if len(series) < 4:
        return []

    mean = profile.stats.get("mean", series.mean())
    std = profile.stats.get("std", series.std())

    if std == 0 or np.isnan(std):
        return []

    z_scores = (df[col] - mean) / std
    outlier_mask = z_scores.abs() > config.zscore_threshold
    affected = df.index[outlier_mask & df[col].notna()].tolist()

    if not affected:
        return []

    severity = min(len(affected) / max(len(series), 1) * 5, 1.0)

    return [AnomalyReport(
        column=col,
        issue_type="outlier_zscore",
        severity=round(severity, 4),
        affected_indices=affected,
        missingness_class="unknown",
        context_stats={
            "mean": mean,
            "std": std,
            "threshold": config.zscore_threshold,
            "n_outliers": len(affected),
        },
    )]


def _detect_schema_drift(
    df: pd.DataFrame,
    reference_df: pd.DataFrame,
) -> list[AnomalyReport]:
    """
    Detect schema drift between current and reference DataFrames.

    Checks:
        - Missing columns
        - Dtype changes
        - Severe distribution shift (mean shift > 2 std of reference)

    Args:
        df: Current DataFrame.
        reference_df: Reference (historical) DataFrame.

    Returns:
        List of AnomalyReport for each drifted column.
    """
    reports = []
    ref_cols = set(reference_df.columns)
    cur_cols = set(df.columns)

    # Missing columns
    for col in ref_cols - cur_cols:
        reports.append(AnomalyReport(
            column=col,
            issue_type="schema_drift",
            severity=1.0,
            affected_indices=[],
            missingness_class="unknown",
            context_stats={"reason": "column_missing_in_current"},
        ))

    # Dtype and distribution checks for shared columns
    for col in ref_cols & cur_cols:
        ref_series = reference_df[col].dropna()
        cur_series = df[col].dropna()

        if str(reference_df[col].dtype) != str(df[col].dtype):
            reports.append(AnomalyReport(
                column=col,
                issue_type="schema_drift",
                severity=0.8,
                affected_indices=[],
                missingness_class="unknown",
                context_stats={
                    "reason": "dtype_changed",
                    "ref_dtype": str(reference_df[col].dtype),
                    "cur_dtype": str(df[col].dtype),
                },
            ))
            continue

        if pd.api.types.is_numeric_dtype(ref_series) and len(ref_series) > 5 and len(cur_series) > 5:
            ref_mean, ref_std = ref_series.mean(), ref_series.std()
            cur_mean = cur_series.mean()
            if ref_std > 0 and abs(cur_mean - ref_mean) > 2 * ref_std:
                reports.append(AnomalyReport(
                    column=col,
                    issue_type="schema_drift",
                    severity=0.6,
                    affected_indices=[],
                    missingness_class="unknown",
                    context_stats={
                        "reason": "distribution_shift",
                        "ref_mean": ref_mean,
                        "cur_mean": cur_mean,
                        "shift_in_std": abs(cur_mean - ref_mean) / ref_std,
                    },
                ))

    logger.debug("schema drift check complete", n_drift_reports=len(reports))
    return reports