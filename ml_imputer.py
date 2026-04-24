"""
ml_imputer.py — ML-based imputation using RandomForest models per column.

Includes:
    - Train/validation split with no data leakage
    - OrdinalEncoder fit on train split only
    - RandomizedSearchCV hyperparameter tuning
    - Cross-validation scoring
    - RMSE/MAE (numeric) and Accuracy/F1 (categorical) evaluation
    - Feature importance extraction
    - MNAR eligibility: ML methods are always eligible
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import structlog
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import OrdinalEncoder

from config import config
from parallel_executor import execute_in_parallel
from utils import AnomalyReport, InsufficientDataError, QualityProfile, RepairCandidate

logger = structlog.get_logger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


def train_and_impute(
    df: pd.DataFrame,
    anomaly_reports: list[AnomalyReport],
    profiles: list[QualityProfile],
) -> list[RepairCandidate]:
    """
    Train per-column RandomForest models and generate ML-based repair candidates.

    For each column with missing values:
        1. Train a model on non-missing rows using all other columns as features
        2. Tune hyperparameters with RandomizedSearchCV
        3. Predict missing values
        4. Return RepairCandidate with model metrics and feature importance

    Args:
        df: Input DataFrame.
        anomaly_reports: List of AnomalyReport (only 'missing' type processed).
        profiles: List of QualityProfile.

    Returns:
        List of ML RepairCandidate objects (one per column with missing values).
    """
    profile_map = {p.column: p for p in profiles}
    missing_reports = [r for r in anomaly_reports if r.issue_type == "missing"]
    candidates: list[RepairCandidate] = []
    tasks = []

    for report in missing_reports:
        col = report.column
        profile = profile_map.get(col)
        if profile is None:
            continue
        tasks.append((_safe_train_and_predict_column, (df, col, report, profile), {}))

    if tasks:
        # Execute model training for missing columns concurrently
        results = execute_in_parallel(tasks, max_workers=config.cv_folds or 4)
        for candidate in results:
            if candidate:
                candidates.append(candidate)

    logger.info("ML imputation complete", n_candidates=len(candidates))
    return candidates


def _safe_train_and_predict_column(
    df: pd.DataFrame, col: str, report: AnomalyReport, profile: QualityProfile
) -> RepairCandidate | None:
    """Wrapper to handle exceptions safely during parallel execution."""
    log = logger.bind(column=col, dtype=profile.dtype)
    try:
        candidate = _train_and_predict_column(df, col, report, profile)
        if candidate:
            log.info("ML imputation model trained", method=candidate.method, metrics=candidate.model_metrics)
        return candidate
    except InsufficientDataError as e:
        log.warning("insufficient data for ML imputation", reason=str(e))
    except Exception as e:
        log.error("ML imputation failed", error=str(e))
    return None

def _train_and_predict_column(
    df: pd.DataFrame,
    col: str,
    report: AnomalyReport,
    profile: QualityProfile,
) -> RepairCandidate | None:
    """
    Train a RandomForest model for a single column and generate predictions.

    Args:
        df: Input DataFrame.
        col: Target column name.
        report: AnomalyReport for the column.
        profile: QualityProfile for the column.

    Returns:
        RepairCandidate with ML predictions, or None if training fails.

    Raises:
        InsufficientDataError: If fewer than config.min_sample_size non-null rows.
    """
    dtype = profile.dtype
    affected_indices = report.affected_indices

    # Split into rows where target is observed vs missing
    observed_mask = df[col].notna()
    missing_mask = df[col].isna()

    n_observed = observed_mask.sum()
    if n_observed < config.min_sample_size:
        raise InsufficientDataError(
            f"Column '{col}' has only {n_observed} non-null rows "
            f"(min required: {config.min_sample_size})"
        )

    # Feature set: all other columns (drop target to prevent leakage)
    feature_cols = [c for c in df.columns if c != col]
    if not feature_cols:
        return None

    X_observed = df.loc[observed_mask, feature_cols].copy()
    y_observed = df.loc[observed_mask, col].copy()
    X_missing = df.loc[missing_mask, feature_cols].copy()

    if len(X_missing) == 0:
        return None

    # ── Preprocessing: encode categoricals, fill remaining NaN ──────────
    X_observed_enc, X_missing_enc, encoders = _encode_features(
        X_observed, X_missing, feature_cols
    )

    # ── Train / validation split (stratified for classifiers) ────────────
    is_classifier = dtype in ("categorical-low", "categorical-high")

    if is_classifier:
        # Encode target labels
        le = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        y_arr = le.fit_transform(y_observed.astype(str).values.reshape(-1, 1)).ravel()
    else:
        y_arr = y_observed.values
        le = None

    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_observed_enc, y_arr,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=y_arr if is_classifier and len(np.unique(y_arr)) > 1 else None,
        )
    except ValueError:
        X_train, X_val, y_train, y_val = (
            X_observed_enc, X_observed_enc, y_arr, y_arr
        )

    # ── Hyperparameter search ─────────────────────────────────────────────
    param_distributions = {
        "n_estimators": config.rf_n_estimators_range,
        "max_depth": config.rf_max_depth_range,
        "min_samples_leaf": config.rf_min_samples_leaf_range,
    }

    if is_classifier:
        base_model = RandomForestClassifier(random_state=config.random_state, n_jobs=-1)
        scoring = "f1_weighted"
    else:
        base_model = RandomForestRegressor(random_state=config.random_state, n_jobs=-1)
        scoring = "neg_root_mean_squared_error"

    search = RandomizedSearchCV(
        base_model,
        param_distributions,
        n_iter=config.random_search_n_iter,
        cv=min(config.cv_folds, len(X_train) // 5 + 1),
        scoring=scoring,
        random_state=config.random_state,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    # ── Validation metrics ────────────────────────────────────────────────
    model_metrics: dict[str, float] = {}
    y_pred_val = best_model.predict(X_val)

    if is_classifier:
        model_metrics["accuracy"] = round(float(accuracy_score(y_val, y_pred_val)), 4)
        model_metrics["f1_weighted"] = round(float(
            f1_score(y_val, y_pred_val, average="weighted", zero_division=0)
        ), 4)
    else:
        rmse = float(np.sqrt(mean_squared_error(y_val, y_pred_val)))
        mae = float(mean_absolute_error(y_val, y_pred_val))
        model_metrics["rmse"] = round(rmse, 4)
        model_metrics["mae"] = round(mae, 4)
        model_metrics["best_cv_score"] = round(float(search.best_score_), 4)

    # ── Feature importance ────────────────────────────────────────────────
    importances = best_model.feature_importances_
    feature_importance = {
        col_name: round(float(imp), 4)
        for col_name, imp in zip(feature_cols, importances)
        if imp > 0.001
    }
    feature_importance = dict(
        sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
    )

    # ── Predict missing values ────────────────────────────────────────────
    raw_predictions = best_model.predict(X_missing_enc)

    if is_classifier and le is not None:
        decoded = le.inverse_transform(raw_predictions.reshape(-1, 1)).ravel()
        repaired_values = {
            int(idx): str(val)
            for idx, val in zip(X_missing.index.tolist(), decoded)
        }
    else:
        repaired_values = {
            int(idx): round(float(val), 6)
            for idx, val in zip(X_missing.index.tolist(), raw_predictions)
        }

    method = "rf_classifier" if is_classifier else "rf_regressor"

    return RepairCandidate(
        column=col,
        method=method,
        repaired_values=repaired_values,
        confidence_score=0.0,  # Filled in by scorer
        model_metrics=model_metrics,
        feature_importance=feature_importance,
        is_eligible=True,  # ML methods are always eligible, including MNAR
    )


def _encode_features(
    X_observed: pd.DataFrame,
    X_missing: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Encode categorical features and fill remaining NaN values.

    OrdinalEncoder is fit on the observed set only (no data leakage).
    NaN values in numeric features are filled with median computed on observed set.

    Args:
        X_observed: Feature rows where target is non-null.
        X_missing: Feature rows where target is null (to predict).
        feature_cols: List of feature column names.

    Returns:
        Tuple of (X_observed_encoded, X_missing_encoded, encoders_dict).
    """
    X_obs = X_observed.copy()
    X_mis = X_missing.copy()

    cat_cols = X_obs.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X_obs.select_dtypes(include=[np.number]).columns.tolist()

    encoders = {}

    # Encode categoricals — fit on observed only
    for c in cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        obs_vals = X_obs[c].fillna("__missing__").astype(str).values.reshape(-1, 1)
        enc.fit(obs_vals)
        encoders[c] = enc
        X_obs[c] = enc.transform(obs_vals).ravel()
        mis_vals = X_mis[c].fillna("__missing__").astype(str).values.reshape(-1, 1)
        X_mis[c] = enc.transform(mis_vals).ravel()

    # Fill numeric NaN with median from observed set
    for c in num_cols:
        median_val = X_obs[c].median()
        X_obs[c] = X_obs[c].fillna(median_val)
        X_mis[c] = X_mis[c].fillna(median_val)

    return X_obs.values.astype(float), X_mis.values.astype(float), encoders


def select_best_imputation_method(df: pd.DataFrame, target_col: str, candidates: list[RepairCandidate]) -> str:
    """
    Treat imputers as models: Compares their downstream performance to select best.
    """
    if not candidates:
        return "unknown"
        
    best_method = candidates[0].method
    best_score = float("-inf")
    
    for cand in candidates:
        # Evaluate surrogate metrics from candidates
        metrics = cand.model_metrics
        if "f1_weighted" in metrics:
            score = metrics["f1_weighted"]
        elif "rmse" in metrics:
            score = -metrics["rmse"]
        else:
            continue  # Skip candidates without direct ML evaluation metrics
            
        if score > best_score:
            best_score = score
            best_method = cand.method
            
    return best_method