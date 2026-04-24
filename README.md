# Adaptive Autonomous Data Quality Engine (AADQE)

The Adaptive Autonomous Data Quality Engine (AADQE) is an advanced, machine-learning-driven pipeline for profiling datasets, detecting anomalies, and intelligently repairing missing or corrupted data. It uses a Multi-Armed Bandit (UCB1) approach to dynamically learn the best repair strategies based on data types, missingness mechanisms (MCAR, MAR, MNAR), and user feedback.

## Architecture Overview

1. **Data Profiler & Anomaly Detector**: Identifies column types (semantic dtypes) and flags missing values, IQR/Z-score outliers, and schema drift. It uses a custom Little's MCAR test to classify the missingness mechanism.
2. **Dependency Graph Builder**: Constructs a directed acyclic graph (DAG) of column dependencies using Pearson correlation and Mutual Information to ensure multivariate consistency during repairs.
3. **Candidate Generators**: 
   - **Statistical**: Mean, median, mode, forward/backward fill.
   - **ML Imputer**: Trains isolated `RandomForestRegressor` and `RandomForestClassifier` models per column, utilizing RandomizedSearchCV to prevent data leakage.
4. **Scoring & Constraint Engine**: Evaluates each repair candidate against accuracy, graph consistency, distribution similarity, and variance preservation.
5. **Adaptive Selector (UCB1 Bandit)**: Partitions strategies by `(dtype, missingness_class)` and balances exploration of new methods against the exploitation of known high-reward methods.
6. **Feedback Logger & Drift Analyzer**: Captures user feedback (accepted/corrected/rejected), updating the bandit's reward model. It continuously monitors the Population Stability Index (PSI) of confidence scores to invalidate stale models upon detecting concept drift.

## Context-Aware Preprocessing Recommender
An intelligent, decision-driven rule engine that analyzes EDA reports, anomaly detections, and model context to suggest the most appropriate preprocessing actions for each column:
- **Identifier Detection**: Automatically drops columns where `unique_count == total_count` or name matches ID patterns (`id`, `key`, `uuid`, `index`).
- **Smart Scaling**: Only recommends scaling when a feature's range differs >10× from peers; references mutual information to conditionally recommend scaling for linear/distance models.
- **Outlier Handling**: Recommends `remove` (< 5% outliers), `clip` (5–15%), or `keep` (> 15%) based on outlier density, preventing blanket removal of natural variation.
- **Model-Aware Actions**: Integrates with `model_registry.py` to tailor preprocessing to the target estimator (e.g., SVM needs scaling, tree models don't).

## AutoML & Preprocessing Extensions
The system is further augmented with a full End-to-End Data Prep flow ensuring absolute zero data leakage:
1. **Leakage Guard & Pipeline Generators**: Uses native `sklearn.pipeline.Pipeline` splitting data rigorously before Target Encoding or Scaling.
2. **Pipeline Builder** (`pipeline_builder.py`): Constructs structured, human-readable preprocessing plans from recommended actions for UI rendering and reproducibility.
3. **Model Registry** (`model_registry.py`): Centralized model-context store defining scaling needs, missing-value tolerance, and encoding preferences per estimator type.
4. **SHAP Explainability** (`shap_explainer.py`): Global feature-importance extraction via SHAP for model transparency.
5. **Meta-Learning & AutoML**: Remembers winning configurations by dataset fingerprint. Evaluates cross-validation performance to select preprocessing dynamically.

## Setup Instructions

Ensure you have Python 3.9+ installed.

```bash
# 1. Clone the repository and navigate to the root directory
cd data_quality_engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the CLI help command to verify installation
python main.py --help
```

---

## Sample Run

Assume we have a synthetic 500-row dataset `users.csv` with injected missingness.

### 1. Anomaly Detection
```bash
$ python main.py detect users.csv

Anomaly in 'age':
  Issue: missing
  Severity: 0.3000
  Missingness Class: MAR
  Affected rows: 75
  Context: {'missing_count': 75, 'missing_pct': 0.15, 'missingness_class': 'MAR'}

Anomaly in 'salary':
  Issue: missing
  Severity: 0.1000
  Missingness Class: MNAR
  Affected rows: 25
  Context: {'missing_count': 25, 'missing_pct': 0.05, 'missingness_class': 'MNAR'}
```

### 2. Adaptive Repair
```bash
$ python main.py repair users.csv repaired_users.csv

[2026-04-24T06:50:00.000Z] [info     ] starting pipeline execution    shape=(500, 5)
[2026-04-24T06:50:01.000Z] [info     ] ML imputation model trained    column=age method=rf_regressor
[2026-04-24T06:50:02.000Z] [info     ] ML imputation model trained    column=salary method=rf_regressor
[2026-04-24T06:50:03.000Z] [info     ] adaptive selector chose candidate column=age confidence=0.8412 method=rf_regressor partition=numeric-continuous__MAR
[2026-04-24T06:50:03.000Z] [info     ] adaptive selector chose candidate column=salary confidence=0.7915 method=ffill partition=numeric-continuous__MNAR

Applied 'rf_regressor' to 'age' (confidence: 0.8412)
Applied 'ffill' to 'salary' (confidence: 0.7915)

Repaired dataset saved to repaired_users.csv
```
*Note: For the 'salary' column (MNAR), mean/median imputations were correctly gated/blocked, allowing the UCB bandit to explore `ffill` and ML approaches.*

### 3. Bandit Statistics
```bash
$ python main.py bandit-stats

{
  "numeric-continuous__MAR": {
    "partition_key": "numeric-continuous__MAR",
    "total_pulls": 4,
    "arms": {
      "rf_regressor": {
        "pull_count": 1,
        "mean_reward": 0.8412,
        "total_reward": 0.8412
      },
      "mean": {
        "pull_count": 1,
        "mean_reward": 0.6500,
        "total_reward": 0.6500
      }
    }
  },
  "numeric-continuous__MNAR": {
    "partition_key": "numeric-continuous__MNAR",
    "total_pulls": 2,
    "arms": {
      "ffill": {
        "pull_count": 1,
        "mean_reward": 0.7915,
        "total_reward": 0.7915
      }
    }
  }
}
```

### 4. Benchmarking
```bash
$ python main.py benchmark clean_users.csv age

[MCAR @ 5.0%] Strategy: rf_regressor | RMSE: 2.145 | Acc: 0.0 | Regret: 0.125
[MCAR @ 15.0%] Strategy: rf_regressor | RMSE: 3.012 | Acc: 0.0 | Regret: 0.150
[MAR @ 5.0%] Strategy: rf_regressor | RMSE: 2.890 | Acc: 0.0 | Regret: 0.180
[MAR @ 30.0%] Strategy: mean | RMSE: 5.412 | Acc: 0.0 | Regret: 0.420
[MNAR @ 15.0%] Strategy: ffill | RMSE: 4.105 | Acc: 0.0 | Regret: 0.315
```

---

## Patent Novelty Claims

The following independent claims describe the novel computational mechanisms introduced by the AADQE system:

**Claim 1: Context-Aware Multi-Armed Bandit Partitioning for Data Imputation**
A system and method for autonomously selecting data repair strategies, comprising:
a. Classifying the target data column into a multidimensional state space defined by semantic data type (e.g., continuous-numeric, categorical-high) and a calculated missingness mechanism (MCAR, MAR, MNAR);
b. Maintaining an independent Upper Confidence Bound (UCB) multi-armed bandit instance for each state space partition;
c. Mapping user-provided feedback (accepted, corrected, rejected) into continuous reward signals to dynamically update the exploitation probability of the bandit arms across subsequent datasets sharing identical state characteristics.

**Claim 2: Propagation of Imputations via Multivariate Dependency Graphs**
A method for dependency-aware data imputation, comprising:
a. Constructing a directed acyclic graph representing column dependencies, wherein edges between numeric features are weighted by Pearson correlation, and edges between categorical and numeric features are weighted by mutual information (MI);
b. Generating repair candidates that traverse the dependency graph to enforce multivariate consistency, ensuring that an imputation in a source column actively updates predicted values in downstream dependent columns before final confidence scoring.

**Claim 3: Autonomous Missingness Gating using Statistical Heuristics**
A method for computationally restricting invalid statistical imputations, comprising:
a. Executing a heuristic statistical test on anomalous columns to classify missing values into Missing Completely At Random (MCAR), Missing At Random (MAR), or Missing Not At Random (MNAR);
b. Autonomously enforcing an eligibility gate that blocks univariate statistical generation (mean, median, and mode imputation) exclusively when the column is classified as MNAR, thereby preventing the introduction of heavy structural bias without requiring human oversight.

**Claim 4: Dual-Sink Feedback and Semantic Drift Invalidation**
A system for continuous autonomous model maintenance, comprising:
a. A dual-sink logging architecture that simultaneously records repair actions to an operational database and an append-only columnar analytics sink;
b. A drift detection engine that computes a Population Stability Index (PSI) over sliding windows of repair confidence scores;
c. An automated invalidation trigger that flushes cached Machine Learning models and prunes low-reward bandit arms when the computed PSI exceeds a configurable threshold, forcing the system into a renewed state of exploration.

 Overall Project Workflow
Your engine operates in a multi-stage pipeline:

Ingestion & Profiling: Data is ingested (CSV/Parquet), its schema is inferred, and deep statistical profiling is done to calculate metrics (missingness, distribution, variance, entropy).
EDA & Anomaly Detection: The engine flags missing values, identifies outlier records, and determines the missingness mechanism (MCAR, MAR, MNAR). It also generates a general Exploratory Data Analysis (EDA) report.
Context & Dependency Tracking: A dependency graph is built using Pearson correlation and Mutual Information to understand how columns relate to each other.
Repair Generation: The system proposes multiple "repair candidates" to fix the data. These range from simple statistical imputations (mean, median, mode, forward/backward fill) to complex ML models (Random Forest regressors/classifiers).
Scoring & Cost Optimization: Each candidate is scored based on accuracy, variance preservation, and graph consistency, and then penalized if the algorithm is computationally expensive.
Adaptive Selection (Bandit): A UCB1 Multi-Armed Bandit selects the best repair strategy, balancing the exploration of new methods with the exploitation of known successful methods based on past feedback.
Lineage & Execution: The selected actions are executed, and a tracker maintains the history of every modified cell. The pipeline can generate completely scikit-learn compatible pipelines and automatically evaluate/optimize them.
Feedback, Drift & Meta-Learning: As users accept or reject repairs, a feedback logger records this into an SQLite and Parquet store. Every batch, it calculates Population Stability Index (PSI) drift; if drift is high, it invalidates stale models and forces retraining. Meta-learning saves insights for future datasets based on their schema fingerprint.
📂 What Each File Does
Here is a breakdown of the codebase you have created, grouped by functionality:

1. Core Orchestration & Ingestion
execution_engine.py: The "brain." Coordinates the full flow from profiling and anomaly detection to graph building, repair generation, adaptive selection, and execution.
data_ingestion.py: Ingests CSV or Parquet files, infers column types (continuous, discrete, categorical, temporal), and identifies the target column.
main.py: Your Command Line Interface (CLI) built with Typer. Contains commands like profile, detect, repair, benchmark, feedback, eda, and full_flow.
utils.py: A central hub containing all inter-module Data Contracts (dataclasses like QualityProfile, AnomalyReport), custom Exception classes (like StaleModelError), logging configuration (structlog), column classification, and Little's MCAR/MAR/MNAR tests.
2. Profiling & Detection
data_profiler.py: Computes robust statistical distributions (mean, std, quartiles, entropy, mode) for each column.
eda_engine.py: Automated Exploratory Data Analysis. Calculates correlations, mutual information (MI), and identifies broad quality issues like duplicates or constant columns.
preprocessing_recommender.py: A context-aware rule engine that suggests preprocessing steps (e.g., drop, impute, scale, clip outliers, target-encode) based on EDA and anomaly reports.
schema_matcher.py: Uses fuzzy string matching (Levenshtein) and KS distribution tests to align schemas across two different dataset variants.
3. Graph, Repairs & Imputation
graph_builder.py: Uses NetworkX to build a dependency graph between columns based on Pearson correlation and Mutual Information to trace how variables influence each other.
repair_generator.py: Generates statistical repair candidates (mean, median, mode, forward-fill, backward-fill) for missing values.
ml_imputer.py: Uses Scikit-Learn RandomForestRegressor or RandomForestClassifier with RandomizedSearchCV to train ML models per column to impute missing data without data leakage.
4. Scoring & Adaptive Selection
scorer.py: Computes confidence scores for each candidate based on accuracy, graph dependency, distribution similarity, and variance.
cost_model.py: Penalizes computationally expensive repair strategies (like Random Forests) so the engine prefers simpler methods when confidence is similar.
adaptive_selector.py: Implements the UCB1 Multi-Armed Bandit logic, partitioned by dtype and missingness_class. This decides which repair method to use.
selector.py: A simple static baseline selector that just picks the highest confidence score (useful for comparing against the bandit).
5. Feedback, Lineage & Logging
feedback_logger.py: A dual-sink event logger (SQLite + Parquet) that records repair actions, rewards, and automatically computes PSI drift every $N$ batches to flag stale models.
strategy_learner.py: Translates user feedback (e.g., 'accepted', 'corrected', 'rejected') into numeric rewards for the UCB1 bandit and maintains global method leaderboards.
lineage_tracker.py: Tracks the cell-level history of every repaired value, mapping original values to the candidates considered and the final action taken.
explainability.py: Breaks down the candidate scores into constituent weights, exposes ML feature importance, and reveals graph-based column influences.
6. ML Pipelines & Meta-Learning
pipeline_generator.py: Automatically generates multiple Scikit-Learn preprocessing pipelines based on recommended actions.
evaluation_engine.py: Evaluates pipelines using Stratified K-Fold or K-Fold cross-validation using Random Forests as the baseline model.
pipeline_optimizer.py: Picks the winning ML pipeline by looking at the mean CV score minus the standard deviation (penalizing instability).
leakage_guard.py: Ensures data is strictly split (train/test) before any transformations occur to prevent data leakage.
model_persistence.py: A versioned registry using joblib that tracks trained models by column and dataset hash, throwing errors if a model goes stale.
meta_learning.py: Stores fingerprints and the best-performing ML pipelines across datasets.
transfer_learning.py: Transfers knowledge (bandit stats) from one dataset to another based on semantic column types.
strategy_pruner.py: Dynamically removes bandit arms (repair methods) that consistently yield negative rewards.
drift_analyzer.py: Analyzes column-level semantic drift between pre/post repairs or across dataset versions.
fingerprint.py: Generates a fast SHA-256 hash representing the shape and schema of a dataset.
7. APIs & Web Interfaces
api.py: A FastAPI application exposing endpoints (/profile, /repair, /full-flow) for RESTful interaction.
web_app.py: A full web interface with HTML/JS and FastAPI that lets users drag-and-drop a CSV, runs the whole pipeline, and renders a visual dashboard with metrics, anomalies, profiles, recommendations (with color-coded action badges), and a download link for the repaired file.

### Web App Quick Start
```bash
# Start the server
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000

# Open http://127.0.0.1:8000 in your browser and upload a CSV
```

8. Model Context & Explainability
model_registry.py: Stores per-estimator preferences (scaling, encoding, missing-value handling) for SVM, Random Forest, XGBoost, Neural Network, etc.
model_profiler.py: Profiles trained ML models for latency, memory, and complexity metrics.
shap_explainer.py: Extracts globally averaged SHAP values for model transparency and feature importance.
knowledge_base.py: Persistent JSON store mapping dataset fingerprints to winning pipeline configurations.
preprocessing_adapter.py: Adapts preprocessing actions into concrete sklearn transformations based on model context.
confidence_calibrator.py: Calibrates repair confidence scores using isotonic regression for more reliable uncertainty estimates.
cache_manager.py: LRU cache for expensive operations like graph building and ML imputation training.
experiment_runner.py: Orchestrates A/B experiments across multiple pipeline configurations and logs results.
9. Utilities & Testing
parallel_executor.py: Runs independent column-level operations (like ML imputation training) concurrently to speed up processing.
diagnose.py: A custom diagnostic script to check for Python syntax and import errors across the whole project.
replay_engine.py: A debugging tool that records and replays function calls.
test_*.py files: Pytest placeholders outlining the intents for unit testing different components (ml_imputer, utils, data_profiler, anomaly_detector, adaptive_selector).