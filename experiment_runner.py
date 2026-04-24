"""
experiment_runner.py — Benchmarking and simulation engine.

Simulates missingness (MCAR, MAR, MNAR) at various thresholds (5%, 15%, 30%)
and evaluates the adaptive repair pipeline against ground-truth data.
Computes RMSE, MAE, F1, Accuracy, and Bandit Regret.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from config import config
from execution_engine import ExecutionEngine
from utils import BenchmarkReport, classify_column_type

logger = structlog.get_logger(__name__)


def inject_missingness(
    df: pd.DataFrame, target_col: str, mechanism: str, pct: float
) -> pd.DataFrame:
    """
    Inject artificial missingness into a target column.
    """
    df_corrupt = df.copy()
    n_missing = int(len(df) * pct)
    
    if n_missing == 0:
        return df_corrupt
        
    np.random.seed(config.random_state)
    
    if mechanism == "MCAR":
        idx = np.random.choice(df.index, n_missing, replace=False)
        df_corrupt.loc[idx, target_col] = np.nan
        
    elif mechanism == "MAR":
        # Correlate missingness with another column
        other_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
        if other_cols:
            other_col = other_cols[0]
            # Missing when other col is in the lower quantiles
            idx = df.sort_values(other_col).index[:n_missing]
            df_corrupt.loc[idx, target_col] = np.nan
        else:
            idx = np.random.choice(df.index, n_missing, replace=False)
            df_corrupt.loc[idx, target_col] = np.nan
            
    elif mechanism == "MNAR":
        # Missingness depends on the value of the target column itself (e.g. top values missing)
        try:
            idx = df.sort_values(target_col, ascending=False).index[:n_missing]
            df_corrupt.loc[idx, target_col] = np.nan
        except TypeError:
            idx = np.random.choice(df.index, n_missing, replace=False)
            df_corrupt.loc[idx, target_col] = np.nan
            
    return df_corrupt


def run_experiments(df_clean: pd.DataFrame, target_col: str) -> list[BenchmarkReport]:
    """
    Run a full suite of missingness simulations and benchmark the engine.
    """
    mechanisms = ["MCAR", "MAR", "MNAR"]
    percentages = [0.05, 0.15, 0.30]
    
    engine = ExecutionEngine()
    reports: list[BenchmarkReport] = []
    
    dtype = classify_column_type(df_clean[target_col])
    is_classifier = dtype in ("categorical-low", "categorical-high")
    
    for mech in mechanisms:
        for pct in percentages:
            logger.info("running benchmark iteration", mechanism=mech, pct=pct)
            
            df_corrupt = inject_missingness(df_clean, target_col, mech, pct)
            corrupt_mask = df_corrupt[target_col].isna()
            
            df_repaired, actions = engine.execute_pipeline(df_corrupt)
            
            if not actions:
                continue
                
            # Evaluate specifically on the injected missing cells
            y_true = df_clean.loc[corrupt_mask, target_col]
            y_pred = df_repaired.loc[corrupt_mask, target_col]
            
            # Find the action applied to this column
            target_action = next((a for a in actions if a.column == target_col), None)
            strategy = target_action.method if target_action else "unknown"
            
            # Bandit regret proxy: difference between perfect confidence (1.0) and chosen confidence
            regret = 1.0 - (target_action.confidence if target_action else 0.0)
            
            rmse, mae, f1, acc = 0.0, 0.0, 0.0, 0.0
            
            if len(y_true) > 0 and len(y_pred) > 0:
                if is_classifier:
                    y_true_str = y_true.astype(str)
                    y_pred_str = y_pred.astype(str)
                    acc = float(accuracy_score(y_true_str, y_pred_str))
                    f1 = float(f1_score(y_true_str, y_pred_str, average="weighted", zero_division=0))
                else:
                    # Numeric evaluation
                    # Coerce to float to prevent type errors with object/mixed arrays
                    try:
                        y_true_num = pd.to_numeric(y_true, errors='coerce').fillna(0)
                        y_pred_num = pd.to_numeric(y_pred, errors='coerce').fillna(0)
                        rmse = float(np.sqrt(mean_squared_error(y_true_num, y_pred_num)))
                        mae = float(mean_absolute_error(y_true_num, y_pred_num))
                    except Exception as e:
                        logger.error("metric computation failed", error=str(e))
            
            report = BenchmarkReport(
                strategy=strategy,
                missingness_type=mech,
                missing_pct=pct,
                column=target_col,
                dtype=dtype,
                rmse=round(rmse, 4),
                mae=round(mae, 4),
                f1=round(f1, 4),
                accuracy=round(acc, 4),
                bandit_regret=round(regret, 4),
            )
            reports.append(report)
            
    logger.info("benchmarking complete", total_iterations=len(reports))
    return reports