"""
web_app.py — FastAPI web interface for the Adaptive Autonomous Data Quality Engine.

Upload a CSV, run the full pipeline (profile, detect, EDA, recommend, repair),
and get a comprehensive HTML report plus a downloadable preprocessed file.

Run with:
    uvicorn web_app:app --reload
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd

from data_ingestion import ingest_data
from data_profiler import profile_dataframe
from anomaly_detector import detect_anomalies
from eda_engine import generate_eda_report
from preprocessing_recommender import recommend_preprocessing
from execution_engine import ExecutionEngine
from utils import setup_logging

app = FastAPI(title="AADQE Web Interface", version="1.0.0")
logger = setup_logging()

# Ensure static and temp directories exist
STATIC_DIR = Path(__file__).parent / "static"
TEMP_DIR = Path(__file__).parent / "temp"
STATIC_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Simple HTML template (we'll render inline for simplicity)
INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AADQE — Data Quality Engine</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 40px 20px;
            color: #2d3748;
        }
        .container {
            max-width: 1100px;
            margin: 0 auto;
        }
        .header {
            text-align: center;
            color: white;
            margin-bottom: 40px;
        }
        .header h1 { font-size: 2.75rem; margin-bottom: 12px; font-weight: 700; letter-spacing: -0.02em; }
        .header p { font-size: 1.15rem; opacity: 0.9; font-weight: 300; }
        .card {
            background: white;
            border-radius: 16px;
            padding: 40px;
            margin-bottom: 24px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.15);
        }
        .upload-box {
            border: 2px dashed #cbd5e0;
            background: #f7fafc;
            border-radius: 12px;
            padding: 64px 32px;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        .upload-box:hover, .upload-box.dragover {
            background: #ebf4ff;
            border-color: #667eea;
        }
        .file-input-wrap { margin: 24px 0; }
        .file-input-wrap input[type="file"] { display: none; }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 14px 32px;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        }
        .btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; box-shadow: none; transform: none; }
        .btn-outline {
            background: white;
            color: #667eea;
            border: 2px solid #667eea;
            box-shadow: none;
            padding: 10px 24px;
        }
        .btn-outline:hover { background: #f8f9ff; }
        .loading { text-align: center; padding: 60px 20px; }
        .spinner {
            width: 50px; height: 50px;
            border: 4px solid #edf2f7;
            border-top-color: #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 24px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .hidden { display: none !important; }
        .section-title {
            font-size: 1.25rem;
            color: #2d3748;
            margin-bottom: 16px;
            padding-bottom: 12px;
            border-bottom: 1px solid #edf2f7;
            font-weight: 600;
        }
        .table-wrapper {
            background: white;
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #edf2f7;
            box-shadow: 0 2px 4px rgba(0,0,0,0.02);
            margin-top: 12px;
        }
        table { width: 100%; border-collapse: collapse; font-size: 0.95rem; }
        th, td { padding: 14px 16px; text-align: left; border-bottom: 1px solid #edf2f7; }
        th {
            background: #f8fafc;
            font-weight: 600;
            color: #4a5568;
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.05em;
        }
        tr:last-child td { border-bottom: none; }
        tr:hover td { background: #fcfcfc; }
        .badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.02em;
        }
        .badge-success { background: #c6f6d5; color: #22543d; }
        .badge-warning { background: #feebc8; color: #744210; }
        .badge-danger { background: #fed7d7; color: #742a2a; }
        .badge-info { background: #e2e8f0; color: #2d3748; }
        .badge-primary { background: #ebf4ff; color: #434190; }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 32px;
        }
        .metric-card {
            background: #f8fafc;
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            border: 1px solid #edf2f7;
            transition: transform 0.2s;
        }
        .metric-card:hover { transform: translateY(-4px); }
        .metric-value {
            font-size: 2.2rem;
            font-weight: 700;
            color: #667eea;
            line-height: 1.2;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #718096;
            margin-top: 8px;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .download-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: #48bb78;
            color: white;
            padding: 14px 32px;
            border-radius: 8px;
            text-decoration: none;
            font-weight: 600;
            margin-top: 16px;
            transition: all 0.2s ease;
            box-shadow: 0 4px 15px rgba(72, 187, 120, 0.3);
        }
        .download-btn:hover { background: #38a169; transform: translateY(-2px); box-shadow: 0 6px 20px rgba(72, 187, 120, 0.4); }
        .alert { padding: 16px 20px; border-radius: 8px; margin-bottom: 20px; font-size: 0.95rem; }
        .alert-info { background: #ebf8ff; color: #2b6cb0; border-left: 4px solid #4299e1; }
        .alert-warning { background: #fffff0; color: #975a16; border-left: 4px solid #ecc94b; }
        .alert-danger { background: #fff5f5; color: #c53030; border-left: 4px solid #f56565; }
        .report-section { margin-bottom: 40px; }
        .fade-in { animation: fadeIn 0.5s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
        .header-actions { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; border-bottom: 1px solid #edf2f7; padding-bottom: 16px; }
        .header-actions h2 { font-size: 1.5rem; color: #2d3748; margin: 0; }
        code { background: #edf2f7; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; color: #e53e3e; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 AADQE</h1>
            <p>Adaptive Autonomous Data Quality Engine — Upload your CSV and get a full quality report</p>
        </div>

        <div class="card" id="uploadCard">
            <div id="errorAlert" class="alert alert-danger hidden"></div>
            <div class="upload-box" id="dropZone">
                <div style="font-size: 3rem; margin-bottom: 16px;">📁</div>
                <h3>Upload your CSV file</h3>
                <p style="color: #888; margin: 8px 0 16px;">Drag & drop a file here, or use the button below</p>
                <div class="file-input-wrap">
                    <input type="file" id="fileInput" accept=".csv,text/csv">
                </div>
                <p id="fileName" style="color: #667eea; font-weight: 500; margin-bottom: 12px;"></p>
                <button class="btn" id="uploadBtn" disabled>Process Dataset</button>
            </div>
        </div>

        <div class="card hidden" id="loadingCard">
            <div class="loading">
                <div class="spinner"></div>
                <h3>Analyzing your dataset...</h3>
                <p style="color: #888; margin-top: 8px;">This may take a minute depending on file size</p>
            </div>
        </div>

        <div class="card hidden" id="reportCard">
            <div id="reportContent"></div>
        </div>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const uploadBtn = document.getElementById('uploadBtn');
        const fileName = document.getElementById('fileName');
        const errorAlert = document.getElementById('errorAlert');
        let selectedFile = null;

        function setFile(file) {
            errorAlert.classList.add('hidden');
            if (!file.name.toLowerCase().endsWith('.csv')) {
                errorAlert.textContent = 'Please upload a CSV file (.csv)';
                errorAlert.classList.remove('hidden');
                return false;
            }
            selectedFile = file;
            fileName.textContent = 'Selected: ' + file.name;
            uploadBtn.disabled = false;
            return true;
        }

        dropZone.addEventListener('dragover', function(e) {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        dropZone.addEventListener('dragleave', function(e) {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        });
        dropZone.addEventListener('drop', function(e) {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                setFile(e.dataTransfer.files[0]);
            }
        });
        dropZone.addEventListener('click', function(e) {
            if(e.target !== fileInput && e.target !== uploadBtn) {
                fileInput.click();
            }
        });
        fileInput.addEventListener('change', function(e) {
            if (e.target.files.length > 0) {
                setFile(e.target.files[0]);
            }
        });

        uploadBtn.addEventListener('click', async function() {
            if (!selectedFile) return;
            document.getElementById('uploadCard').classList.add('hidden');
            document.getElementById('loadingCard').classList.remove('hidden');
            errorAlert.classList.add('hidden');

            var formData = new FormData();
            formData.append('file', selectedFile);

            try {
                var response = await fetch('/process-all', { method: 'POST', body: formData });
                var data = await response.json();
                if (!response.ok) throw new Error(data.error || 'Server error');
                document.getElementById('loadingCard').classList.add('hidden');
                document.getElementById('reportCard').classList.remove('hidden');
                renderReport(data);
            } catch (err) {
                document.getElementById('loadingCard').classList.add('hidden');
                document.getElementById('uploadCard').classList.remove('hidden');
                errorAlert.textContent = 'Error: ' + err.message;
                errorAlert.classList.remove('hidden');
            }
        });

        function renderReport(data) {
            var r = data.report;
            var html = '';
            
            html += '<div class="header-actions fade-in" style="animation-delay: 0s;">';
            html += '<h2>Report: ' + r.overview.file_name + '</h2>';
            html += '<button class="btn btn-outline" onclick="location.reload()">Start Over</button>';
            html += '</div>';

            html += '<div class="report-section fade-in" style="animation-delay: 0.1s;">';
            html += '<div class="metric-grid">';
            html += '<div class="metric-card"><div class="metric-value">' + r.overview.rows.toLocaleString() + '</div><div class="metric-label">Rows</div></div>';
            html += '<div class="metric-card"><div class="metric-value">' + r.overview.columns + '</div><div class="metric-label">Columns</div></div>';
            html += '<div class="metric-card"><div class="metric-value">' + r.overview.missing_cells.toLocaleString() + '</div><div class="metric-label">Missing Cells</div></div>';
            html += '<div class="metric-card"><div class="metric-value">' + r.overview.anomalies_found + '</div><div class="metric-label">Anomalies Found</div></div>';
            html += '</div></div>';

            if (r.anomalies && r.anomalies.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.2s;"><h3 class="section-title">🚨 Anomalies Detected</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Column</th><th>Issue Type</th><th>Severity</th><th>Missingness</th><th>Affected Rows</th></tr></thead><tbody>';
                for (var i = 0; i < r.anomalies.length; i++) {
                    var a = r.anomalies[i];
                    var sevClass = a.severity > 0.7 ? 'badge-danger' : (a.severity > 0.4 ? 'badge-warning' : 'badge-info');
                    html += '<tr><td>' + a.column + '</td><td>' + a.issue_type + '</td><td><span class="badge ' + sevClass + '">' + (a.severity*100).toFixed(0) + '%</span></td><td>' + a.missingness_class + '</td><td>' + a.affected_rows + '</td></tr>';
                }
                html += '</tbody></table></div></div>';
            } else {
                html += '<div class="report-section fade-in" style="animation-delay: 0.2s;"><h3 class="section-title">🚨 Anomalies Detected</h3><div class="alert alert-info">No anomalies detected in this dataset.</div></div>';
            }

            if (r.profiles && r.profiles.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.3s;"><h3 class="section-title">📊 Column Profiles</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Column</th><th>Type</th><th>Missing %</th><th>Unique</th><th>Stats</th></tr></thead><tbody>';
                for (var i = 0; i < r.profiles.length; i++) {
                    var p = r.profiles[i];
                    html += '<tr><td>' + p.column + '</td><td><span class="badge badge-primary">' + p.dtype + '</span></td><td>' + (p.missing_pct*100).toFixed(2) + '%</td><td>' + p.unique_count + '</td><td><code>' + JSON.stringify(p.stats).substring(0,80) + '...</code></td></tr>';
                }
                html += '</tbody></table></div></div>';
            }

            if (r.eda && r.eda.quality_issues && r.eda.quality_issues.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.4s;"><h3 class="section-title">📋 EDA Quality Issues</h3><ul style="padding-left: 20px; color: #4a5568; line-height: 1.6;">';
                for (var i = 0; i < r.eda.quality_issues.length; i++) {
                    html += '<li style="margin-bottom: 8px;">' + r.eda.quality_issues[i] + '</li>';
                }
                html += '</ul></div>';
            }

            if (r.recommendations && r.recommendations.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.5s;"><h3 class="section-title">💡 Preprocessing Recommendations</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Column</th><th>Action</th><th>Reason</th></tr></thead><tbody>';
                for (var i = 0; i < r.recommendations.length; i++) {
                    var rec = r.recommendations[i];
                    var badgeClass = 'badge-success';
                    if (rec.action === 'drop') badgeClass = 'badge-danger';
                    else if (rec.action === 'keep') badgeClass = 'badge-info';
                    else if (rec.action === 'clip_outliers') badgeClass = 'badge-warning';
                    else if (rec.action === 'remove_outliers') badgeClass = 'badge-danger';
                    else if (rec.action === 'impute') badgeClass = 'badge-warning';
                    else if (rec.action === 'transform') badgeClass = 'badge-warning';
                    else if (rec.action === 'scale') badgeClass = 'badge-success';
                    else if (rec.action === 'encode') badgeClass = 'badge-success';
                    html += '<tr><td>' + rec.column + '</td><td><span class="badge ' + badgeClass + '">' + rec.action.replace('_', ' ').toUpperCase() + '</span></td><td>' + rec.reason + '</td></tr>';
                }
                html += '</tbody></table></div></div>';
            }

            if (r.repair_actions && r.repair_actions.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.6s;"><h3 class="section-title">🔧 Repair Actions Applied</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Column</th><th>Method</th><th>Confidence</th></tr></thead><tbody>';
                for (var i = 0; i < r.repair_actions.length; i++) {
                    var ra = r.repair_actions[i];
                    html += '<tr><td>' + ra.column + '</td><td>' + ra.method + '</td><td>' + (ra.confidence*100).toFixed(2) + '%</td></tr>';
                }
                html += '</tbody></table></div></div>';
            }

            if (r.pipelines && r.pipelines.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.6s;"><h3 class="section-title">⚙️ Model-Aware Pipelines Executed</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Pipeline Target</th><th>Pipeline Steps</th></tr></thead><tbody>';
                for (var i = 0; i < r.pipelines.length; i++) {
                    var p = r.pipelines[i];
                    var steps = p.steps.join(' ➔ ').replace(/_/g, ' ');
                    html += '<tr><td style="font-weight: 600;">' + p.name + '</td><td><span class="badge badge-info">' + steps + '</span></td></tr>';
                }
                html += '</tbody></table></div></div>';
            }

            if (r.shap_importance && r.shap_importance.length) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.65s;"><h3 class="section-title">🧠 SHAP Feature Importance</h3>';
                html += '<div class="table-wrapper"><table><thead><tr><th>Feature (Post-transform)</th><th>Importance Score</th></tr></thead><tbody>';
                for (var i = 0; i < Math.min(r.shap_importance.length, 10); i++) {
                    var s = r.shap_importance[i];
                    if(s.importance === 0) continue;
                    html += '<tr><td><code>' + s.feature + '</code></td><td>' + (s.importance).toFixed(4) + '</td></tr>';
                }
                html += '</tbody></table></div></div>';
            }

            if (data.download_url) {
                html += '<div class="report-section fade-in" style="animation-delay: 0.7s; text-align:center; padding: 32px; background: #f8fafc; border-radius: 12px; border: 1px solid #edf2f7;">';
                html += '<h3 class="section-title" style="border:none; padding:0; margin-bottom: 8px;">⬇️ Download Preprocessed Dataset</h3>';
                html += '<p style="color: #718096; margin-bottom: 16px;">The dataset has been cleaned and repaired.</p>';
                html += '<a href="' + data.download_url + '" class="download-btn" download>Download Repaired CSV</a>';
                html += '</div>';
            }

            document.getElementById('reportContent').innerHTML = html;
        }
    </script>
</body>
</html>"""

# Write the HTML file
(STATIC_DIR / "index.html").write_text(INDEX_HTML, encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def serve_index():
    return HTMLResponse(content=INDEX_HTML)


@app.post("/process-all")
async def process_all(file: UploadFile = File(...)):
    """
    Upload a CSV file, run the full data-quality pipeline, and return
    a comprehensive report plus a download URL for the repaired file.
    """
    if not file.filename or not file.filename.endswith(".csv"):
        return JSONResponse(status_code=400, content={"error": "Only CSV files are supported."})

    tmp_path = TEMP_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    repaired_path = tmp_path.with_name(f"repaired_{tmp_path.name}")

    try:
        # Save uploaded file
        content = await file.read()
        tmp_path.write_bytes(content)

        # 1. Ingest
        df, schema = ingest_data(str(tmp_path))

        # 2. Profile
        profiles = profile_dataframe(df)

        # 3. Detect anomalies
        anomaly_reports = detect_anomalies(df, profiles)

        # 4. EDA
        eda_report = generate_eda_report(df, schema)

        # 5. Recommendations (context-aware with anomaly info)
        recommendations = recommend_preprocessing(eda_report, profiles, anomaly_reports)

        # 6. Repair
        engine = ExecutionEngine()
        repaired_df, repair_actions = engine.execute_pipeline(df)
        repaired_df.to_csv(repaired_path, index=False)

        # Build comprehensive report
        total_missing = int(df.isna().sum().sum())

        report = {
            "overview": {
                "rows": len(df),
                "columns": len(df.columns),
                "missing_cells": total_missing,
                "anomalies_found": len(anomaly_reports),
                "file_name": file.filename,
                "processed_at": datetime.now().isoformat(),
            },
            "profiles": [
                {
                    "column": p.column,
                    "dtype": p.dtype,
                    "missing_pct": p.missing_pct,
                    "missing_count": p.missing_count,
                    "unique_count": p.unique_count,
                    "stats": p.stats,
                }
                for p in profiles
            ],
            "anomalies": [
                {
                    "column": a.column,
                    "issue_type": a.issue_type,
                    "severity": a.severity,
                    "missingness_class": a.missingness_class,
                    "affected_rows": len(a.affected_indices),
                }
                for a in anomaly_reports
            ],
            "eda": {
                "quality_issues": eda_report.quality_issues if hasattr(eda_report, "quality_issues") else [],
            },
            "recommendations": [
                {
                    "column": rec.column,
                    "action": rec.action,
                    "reason": rec.reason,
                }
                for rec in recommendations
            ],
            "repair_actions": [
                {
                    "column": ra.column,
                    "method": ra.method,
                    "confidence": ra.confidence,
                }
                for ra in repair_actions
            ],
        }

        download_token = repaired_path.name
        return {
            "report": report,
            "download_url": f"/download/{download_token}",
        }

    except Exception as e:
        logger.error("process-all failed", error=str(e))
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        # Keep the repaired file around for download; clean up original
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/download/{filename}")
def download_file(filename: str):
    file_path = TEMP_DIR / filename
    if not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "File not found or expired."})
    return FileResponse(
        path=file_path,
        filename=filename.replace("repaired_", "").replace(uuid.uuid4().hex + "_", ""),
        media_type="text/csv",)