from __future__ import annotations
import numpy as np
import pandas as pd

def explain_with_shap(model, X_transformed: pd.DataFrame | np.ndarray, feature_names: list[str] | None = None) -> list[dict]:
    """Extract globally averaged SHAP values for model transparency."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
        
        if isinstance(shap_values, list): # Classification
            shap_values = shap_values[1]
            
        importances = np.abs(shap_values).mean(axis=0)
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
            
        results = [{"feature": name, "importance": float(imp)} for name, imp in zip(feature_names, importances)]
        results.sort(key=lambda x: x["importance"], reverse=True)
        return results
        
    except Exception as e:
        return [{"feature": "error", "importance": 0.0, "reason": f"SHAP calculation failed: {str(e)}"}]