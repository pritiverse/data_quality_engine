"""
api.py — FastAPI Deployment Layer for AADQE.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd

from execution_engine import ExecutionEngine
from data_profiler import profile_dataframe
from data_ingestion import ingest_data

app = FastAPI(title="Adaptive Autonomous Data Quality Engine API", version="1.0.0")


def save_upload_file_tmp(upload_file: UploadFile) -> Path:
    """Saves an uploaded file to a temporary location and returns the path."""
    try:
        suffix = Path(upload_file.filename).suffix
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, 'wb') as f:
            f.write(upload_file.file.read())
        return Path(path)
    finally:
        upload_file.file.close()


@app.post("/profile")
def profile_data(file: UploadFile = File(...)):
    """Profile an uploaded dataset and return statistical distributions."""
    tmp_path = save_upload_file_tmp(file)
    try:
        df, schema = ingest_data(str(tmp_path))
        profiles = profile_dataframe(df)
        return {"filename": file.filename, "profiles": [p.__dict__ for p in profiles]}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/repair")
def repair_data(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Run the adaptive repair pipeline and return the repaired dataset as a file."""
    tmp_path = save_upload_file_tmp(file)
    try:
        df, _ = ingest_data(str(tmp_path))
        engine = ExecutionEngine()
        repaired_df, actions = engine.execute_pipeline(df)
        
        out_path = tmp_path.with_name(f"repaired_{tmp_path.name}")
        repaired_df.to_csv(out_path, index=False)
        
        # Clean up the output file after response is sent
        background_tasks.add_task(out_path.unlink, missing_ok=True)
        background_tasks.add_task(tmp_path.unlink, missing_ok=True)
        
        return FileResponse(
            path=out_path, 
            filename=f"repaired_{file.filename}", 
            media_type="text/csv"
        )
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/full-flow")
def run_full_flow(file: UploadFile = File(...), target_col: str | None = None):
    """Run the full data prep, leakage-safe pipeline generation, and AutoML evaluation flow."""
    tmp_path = save_upload_file_tmp(file)
    try:
        engine = ExecutionEngine()
        best_eval = engine.execute_full_flow(str(tmp_path), target_col)
        
        if best_eval:
            return {"pipeline_id": best_eval.pipeline_id, "metrics": best_eval.metrics}
        return {"status": "Flow executed but no evaluation returned (check target column)."}
    finally:
        tmp_path.unlink(missing_ok=True)

@app.post("/full-ml-flow")
def run_full_ml_flow(file: UploadFile = File(...), target_col: str | None = None, model_type: str = "random_forest"):
    """Run the entire Model-Aware, Performance-Driven Data Optimization Engine."""
    tmp_path = save_upload_file_tmp(file)
    try:
        engine = ExecutionEngine()
        results = engine.execute_full_flow(str(tmp_path), target_col, model_type)
        if results:
            return results
        return {"status": "Flow executed but no results returned."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        tmp_path.unlink(missing_ok=True)