from preprocessing_recommender import compute_outlier_pct, _outlier_action
import math

def test_compute_outlier_pct():
    assert math.isclose(compute_outlier_pct(4, 150), 0.0266, abs_tol=0.001)

def test_outlier_action_winsorization():
    action, _ = _outlier_action(0.04)
    assert action == "clip_outliers"