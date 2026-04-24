import pandas as pd
from leakage.leakage_detector import detect_leakage

def test_target_leakage():
    df = pd.DataFrame({
        "target": [1, 2, 3, 4, 5],
        "leaked_feature": [10, 20, 30, 40, 50],
        "safe_feature": [1, 0, 1, 0, 1]
    })
    
    report = detect_leakage(df, "target")
    
    assert len(report) == 1
    assert report[0]["feature"] == "leaked_feature"
    assert report[0]["type"] == "target_leakage"