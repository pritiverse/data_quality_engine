from __future__ import annotations

MODEL_CONFIG = {
    "random_forest": {"needs_scaling": False, "handles_missing": True},
    "xgboost": {"needs_scaling": False, "handles_missing": True},
    "logistic_regression": {"needs_scaling": True, "handles_missing": False},
    "svm": {"needs_scaling": True, "handles_missing": False},
    "knn": {"needs_scaling": True, "handles_missing": False}
}

def get_model_context(model_type: str) -> dict:
    return MODEL_CONFIG.get(model_type, MODEL_CONFIG["random_forest"])