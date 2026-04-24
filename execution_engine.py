"""
execution_engine.py — The main orchestrator.

Chains together profiling, anomaly detection, dependency graph construction,
repair generation, scoring, and adaptive selection.
"""

from __future__ import annotations

import datetime
from typing import Any

import pandas as pd
import networkx as nx
import structlog

from adaptive_selector import adaptive_selector
from anomaly_detector import detect_anomalies
from constraint_engine import validate_candidate_constraints
from data_profiler import profile_dataframe, profiles_to_dict
from graph_builder import build_dependency_graph
from ml_imputer import train_and_impute
from repair_generator import generate_repairs
from scorer import score_candidates
from cost_model import apply_cost_penalties
from lineage_tracker import LineageTracker
from utils import RepairAction, make_arm_id

logger = structlog.get_logger(__name__)


def _sort_reports_topologically(reports, graph):
    """Sort anomalous columns to ensure independent variables are repaired before dependent ones."""
    anomalous_cols = [r.column for r in reports]
    subgraph = graph.graph.subgraph(anomalous_cols).copy()
    
    # Break cycles by removing the weakest edge
    while not nx.is_directed_acyclic_graph(subgraph):
        try:
            cycle = nx.find_cycle(subgraph)
            weakest_edge = min(cycle, key=lambda edge: subgraph[edge[0]][edge[1]].get('weight', 0.0))
            subgraph.remove_edge(*weakest_edge)
        except nx.NetworkXNoCycle:
            break
            
    try:
        sorted_cols = list(nx.topological_sort(subgraph))
        report_map = {r.column: r for r in reports}
        sorted_reports = [report_map[col] for col in sorted_cols if col in report_map]
        # Add any disconnected components that might have been missed
        sorted_reports.extend([r for r in reports if r.column not in sorted_cols])
        return sorted_reports
    except Exception as e:
        logger.warning("topological sort failed, falling back to severity", error=str(e))
        return sorted(reports, key=lambda r: r.severity, reverse=True)


class ExecutionEngine:
    """Orchestrator for the AADQE pipeline."""
    
    def __init__(self) -> None:
        pass

    def execute_pipeline(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[RepairAction]]:
        """
        Run the full repair pipeline on a dataset.
        
        Returns:
            Tuple containing the repaired DataFrame and a list of applied RepairActions.
        """
        logger.info("starting pipeline execution", shape=df.shape)
        
        # 1. Profile
        profiles = profile_dataframe(df)
        profile_map = profiles_to_dict(profiles)
        
        # 2. Detect Anomalies
        reports = detect_anomalies(df, profiles)
        if not reports:
            logger.info("no anomalies detected. pipeline complete.")
            return df, []
            
        # 3. Build Graph
        column_dtypes = {p.column: p.dtype for p in profiles}
        graph = build_dependency_graph(df, column_dtypes)
        
        # 4. Generate Repairs (Statistical + Base)
        stat_candidates = generate_repairs(df, reports, graph)
        
        # 5. Generate Repairs (ML Imputation)
        ml_candidates = train_and_impute(df, reports, profiles)
        
        all_candidates = stat_candidates + ml_candidates
        
        # Group candidates by column
        candidates_by_col = {}
        for cand in all_candidates:
            candidates_by_col.setdefault(cand.column, []).append(cand)
            
        repaired_df = df.copy()
        applied_actions: list[RepairAction] = []
        tracker = LineageTracker()
        
        # 6 & 7. Score & Select for each anomalous column
        for report in reports:
            col = report.column
            profile = profile_map[col]
            col_candidates = candidates_by_col.get(col, [])
            
            if not col_candidates:
                continue
                
            # Score
            score_candidates(col_candidates, repaired_df, graph)
            
            # Cost-Aware Optimization (Workflow Step 24)
            col_candidates = apply_cost_penalties(col_candidates)

            # Constraint Validation
            valid_candidates = [
                c for c in col_candidates 
                if validate_candidate_constraints(c, profile)
            ]
            
            # Lineage Tracking (Workflow Step 16)
            original_vals = {idx: df.loc[idx, col] for idx in report.affected_indices}
            tracker.add_candidates(valid_candidates, original_vals)

            # Select Best Strategy via UCB Bandit
            best_candidate = adaptive_selector.select(valid_candidates, profile, report)
            if best_candidate:
                # Apply repairs
                old_vals: dict[int, Any] = {}
                new_vals: dict[int, Any] = {}
                for idx, new_val in best_candidate.repaired_values.items():
                    old_vals[idx] = repaired_df.loc[idx, col]
                    repaired_df.loc[idx, col] = new_val
                    new_vals[idx] = new_val
                    
                arm_id = make_arm_id(
                    dtype=profile.dtype,
                    missingness_class=report.missingness_class,
                    method=best_candidate.method
                )
                
                action = RepairAction(
                    column=col,
                    method=best_candidate.method,
                    old_values=old_vals,
                    new_values=new_vals,
                    confidence=best_candidate.confidence_score,
                    bandit_arm_id=arm_id,
                    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    propagation_triggered=False
                )
                
                applied_actions.append(action)
                tracker.log_selected_repair(action)
                logger.info("applied repair", column=col, method=best_candidate.method, n_cells=len(new_vals))
                
        logger.info("pipeline execution complete", n_actions=len(applied_actions))
        return repaired_df, applied_actions

    def execute_full_flow(self, file_path: str, target_col: str | None = None, model_type: str = "random_forest") -> Any:
        """
        Integrates ingestion, profiling, EDA, recommendation, pipeline generation, 
        leakage guard, evaluation, optimization, and meta-learning.
        """
        import json
        import joblib
        from pathlib import Path
        from data_ingestion import ingest_data
        from eda_engine import generate_eda_report
        from preprocessing_recommender import recommend_preprocessing
        from pipeline_generator import generate_pipelines
        from leakage_guard import split_and_validate
        from evaluation_engine import evaluate_pipelines
        from pipeline_optimizer import optimize_pipelines
        from leakage_detector import detect_leakage
        from model_registry import get_model_context
        from pipeline_builder import build_structured_pipelines
        from fingerprint import generate_detailed_fingerprint
        from knowledge_base import store_knowledge
        from shap_explainer import explain_with_shap
        
        logger.info("Executing full ML data flow", file=file_path, model_type=model_type)
        
        df, schema = ingest_data(file_path, target_col)
        df_repaired, _ = self.execute_pipeline(df)
        
        leakage_report = detect_leakage(df_repaired, schema.target_column)
        
        task = "classification" if schema.dtypes.get(schema.target_column, "").startswith("categorical") else "regression"
        model_context = get_model_context(model_type)
        
        report = generate_eda_report(df_repaired, schema)
        profiles = profile_dataframe(df_repaired)
        
        actions = recommend_preprocessing(report, profiles, model_context=model_context)
        pipelines = generate_pipelines(actions, schema, model_context)
        
        # Build structured plans for UI
        num_cols = [c for c in schema.columns if c != schema.target_column and schema.dtypes[c].startswith("numeric")]
        cat_cols = [c for c in schema.columns if c != schema.target_column and schema.dtypes[c].startswith("categorical")]
        structured_plans = build_structured_pipelines(actions, num_cols, cat_cols, model_context)
        
        if schema.target_column:
            X_train, X_test, y_train, y_test = split_and_validate(df_repaired, schema)
            
            evals = evaluate_pipelines(pipelines, X_train, y_train, task)
            best_eval = optimize_pipelines(evals)
            
            # Feedback Loop: Use CV optimization to update pipeline-level rewards for current type/task combinations.
            arm_id = f"pipeline__{task}__{model_type}"
            adaptive_selector.update_from_cv(arm_id, best_eval.metrics["mean_cv_score"], best_eval.metrics["std_cv_score"])
            
            f_print = generate_detailed_fingerprint(df_repaired)
            store_knowledge(f_print["hash"], best_eval.pipeline_id, model_type, best_eval.metrics["mean_cv_score"])
            
            # Save Artifacts
            out_dir = Path("outputs")
            out_dir.mkdir(exist_ok=True)
            
            best_pipeline_obj = pipelines[int(best_eval.pipeline_id.split("_")[-1]) - 1]
            best_pipeline_obj.fit(X_train, y_train)
            
            # SHAP Explainability
            X_transformed = best_pipeline_obj.named_steps['preprocessor'].transform(X_train)
            shap_importance = explain_with_shap(best_pipeline_obj.named_steps['model'], X_transformed)
            
            (out_dir / "pipelines.json").write_text(json.dumps(structured_plans, indent=2))
            (out_dir / "fingerprint.json").write_text(json.dumps(f_print, indent=2))
            (out_dir / "shap_importance.json").write_text(json.dumps(shap_importance, indent=2))
            (out_dir / "evaluation_results.csv").write_text("pipeline_id,mean_cv_score,std_cv_score\n" + "\n".join([f'{e.pipeline_id},{e.metrics["mean_cv_score"]},{e.metrics["std_cv_score"]}' for e in evals]))
            
            joblib.dump(best_pipeline_obj, out_dir / "best_pipeline.pkl")
            
            return {
                "eda": {"issues": report.quality_issues},
                "leakage_report": leakage_report,
                "pipelines": structured_plans,
                "shap_importance": shap_importance,
                "best_pipeline": best_eval.pipeline_id,
                "metrics": best_eval.metrics
            }
        return None