"""
main.py — CLI for the Adaptive Autonomous Data Quality Engine.

Uses Typer to provide commands for profiling, anomaly detection,
pipeline execution (repair), benchmarking, and feedback management.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
import structlog

from adaptive_selector import adaptive_selector
from anomaly_detector import detect_anomalies
from data_profiler import profile_dataframe
from execution_engine import ExecutionEngine
from experiment_runner import run_experiments
from feedback_logger import FeedbackLogger
from strategy_learner import StrategyLearner
from utils import setup_logging
from data_ingestion import ingest_data
from eda_engine import generate_eda_report
from preprocessing_recommender import recommend_preprocessing
from pipeline_generator import generate_pipelines
from pipeline_optimizer import optimize_pipelines

app = typer.Typer(help="Adaptive Autonomous Data Quality Engine (AADQE) CLI")
logger = setup_logging()


def load_dataframe(data_path: str) -> pd.DataFrame:
    path = Path(data_path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    elif path.suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


@app.command()
def profile(data_path: str):
    """Profile a dataset and print column statistics."""
    df = load_dataframe(data_path)
    profiles = profile_dataframe(df)
    
    for p in profiles:
        typer.echo(f"Column: {p.column}")
        typer.echo(f"  Type: {p.dtype}")
        typer.echo(f"  Missing: {p.missing_pct*100:.2f}% ({p.missing_count} rows)")
        typer.echo(f"  Unique: {p.unique_count}")
        typer.echo(f"  Stats: {p.stats}\n")


@app.command()
def detect(data_path: str):
    """Detect anomalies (missing, outliers, drift) in a dataset."""
    df = load_dataframe(data_path)
    profiles = profile_dataframe(df)
    reports = detect_anomalies(df, profiles)
    
    if not reports:
        typer.echo("No anomalies detected.")
        return
        
    for r in reports:
        typer.echo(f"Anomaly in '{r.column}':")
        typer.echo(f"  Issue: {r.issue_type}")
        typer.echo(f"  Severity: {r.severity}")
        typer.echo(f"  Missingness Class: {r.missingness_class}")
        typer.echo(f"  Affected rows: {len(r.affected_indices)}")
        typer.echo(f"  Context: {r.context_stats}\n")


@app.command()
def repair(data_path: str, output_path: str):
    """Run the full adaptive repair pipeline on a dataset and save the result."""
    df = load_dataframe(data_path)
    engine = ExecutionEngine()
    
    repaired_df, actions = engine.execute_pipeline(df)
    
    for action in actions:
        typer.echo(f"Applied '{action.method}' to '{action.column}' (confidence: {action.confidence:.4f})")
        
    out_path = Path(output_path)
    if out_path.suffix == ".csv":
        repaired_df.to_csv(out_path, index=False)
    else:
        repaired_df.to_parquet(out_path, index=False)
        
    typer.echo(f"\nRepaired dataset saved to {output_path}")


@app.command()
def benchmark(data_path: str, target_col: str):
    """Run simulation experiments on a clean dataset."""
    df = load_dataframe(data_path)
    reports = run_experiments(df, target_col)
    
    typer.echo(f"\nBenchmark Results for '{target_col}':")
    for r in reports:
        typer.echo(
            f"[{r.missingness_type} @ {r.missing_pct*100}%] Strategy: {r.strategy} "
            f"| RMSE: {r.rmse} | Acc: {r.accuracy} | Regret: {r.bandit_regret}"
        )


@app.command()
def feedback(arm_id: str, user_action: str):
    """
    Submit user feedback for a specific bandit arm.
    user_action must be 'accepted', 'corrected', or 'rejected'.
    """
    feedback_log = FeedbackLogger()
    learner = StrategyLearner(adaptive_selector, feedback_log)
    
    from utils import RepairAction
    import datetime
    
    dummy_action = RepairAction(
        column="unknown", method=arm_id.split("__")[-1],
        old_values={}, new_values={}, confidence=1.0,
        bandit_arm_id=arm_id, timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    
    reward = learner.process_feedback(dummy_action, user_action)
    typer.echo(f"Feedback processed. Reward {reward} applied to arm {arm_id}.")


@app.command()
def bandit_stats():
    """Print the current UCB1 bandit statistics for all partitions."""
    stats = adaptive_selector.get_arm_stats()
    if not stats:
        typer.echo("No bandit stats available (no arms have been pulled).")
    typer.echo(json.dumps(stats, indent=2))


@app.command()
def ingest(data_path: str, target_col: str = None):
    """Ingest data and infer schema."""
    _, schema = ingest_data(data_path, target_col)
    typer.echo(f"Inferred Schema:\nColumns: {schema.columns}\nTarget: {schema.target_column}")


@app.command()
def eda(data_path: str, target_col: str = None):
    """Generate an automated EDA report."""
    df, schema = ingest_data(data_path, target_col)
    report = generate_eda_report(df, schema)
    typer.echo(f"Quality Issues Found: {report.quality_issues}")


@app.command()
def recommend(data_path: str, target_col: str = None):
    """Recommend preprocessing steps."""
    df, schema = ingest_data(data_path, target_col)
    report = generate_eda_report(df, schema)
    profiles = profile_dataframe(df)
    from preprocessing_recommender import recommend_preprocessing
    actions = recommend_preprocessing(report, profiles)
    for action in actions:
        typer.echo(f"{action.column}: {action.action} ({action.reason})")


@app.command()
def full_flow(data_path: str, target_col: str = None):
    """Run the entire ingestion-to-optimization flow."""
    engine = ExecutionEngine()
    best_eval = engine.execute_full_flow(data_path, target_col)
    if best_eval:
        typer.echo(f"\nOptimization Complete!")
        typer.echo(f"Best Pipeline: {best_eval.pipeline_id}")
        typer.echo(f"Metrics: {best_eval.metrics}")


if __name__ == "__main__":
    app()