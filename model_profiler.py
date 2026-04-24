from __future__ import annotations

def profile_model(task: str, model_type: str) -> dict:
    """
    Generates preprocessing configurations specific to target ML models.
    """
    context = {
        "task": task,
        "model_type": model_type,
        "needs_scaling": True,
        "handles_missing": False,
        "prefers_encoding": "onehot"
    }
    
    if model_type in ["random_forest", "xgboost"]:
        context["needs_scaling"] = False
        context["prefers_encoding"] = "label"
        if model_type == "xgboost":
            context["handles_missing"] = True
    elif model_type in ["linear_model", "svm", "knn"]:
        context["needs_scaling"] = True
        context["prefers_encoding"] = "target"
        
    return context