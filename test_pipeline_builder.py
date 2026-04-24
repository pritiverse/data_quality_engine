from pipeline_builder import build_structured_pipelines
from preprocessing_recommender import PreprocessingAction

def test_pipeline_structure():
    actions = [PreprocessingAction(column="A", action="clip_outliers", parameters={}, reason="")]
    plans = build_structured_pipelines(actions, ["A"], [], {"needs_scaling": True, "prefers_encoding": "onehot"})
    
    assert len(plans) == 2
    assert "clip_outliers" in plans[0]["steps"]