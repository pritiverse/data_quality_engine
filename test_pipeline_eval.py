import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from evaluation_engine import evaluate_pipelines

def test_evaluate_pipeline():
    X = pd.DataFrame({"feat1": [1.0, 2.0, float('nan'), 4.0, 5.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    y = pd.Series([0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    
    pipelines = [
        Pipeline([("preprocessor", SimpleImputer(strategy="mean"))])
    ]
    
    evals = evaluate_pipelines(pipelines, X, y, task="classification")
    assert len(evals) == 1
    assert "reward_score" in evals[0].metrics
    assert evals[0].metrics["mean_cv_score"] > 0