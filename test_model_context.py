from model_context.model_profiler import profile_model
from model_context.preprocessing_adapter import adapt_preprocessing
from preprocessing_recommender import PreprocessingAction

def test_model_profiler():
    context = profile_model("classification", "random_forest")
    assert context["needs_scaling"] is False
    assert context["prefers_encoding"] == "label"

def test_preprocessing_adapter():
    context = profile_model("classification", "random_forest")
    actions = [PreprocessingAction(column="A", action="scale", parameters={}, reason="")]
    adapted = adapt_preprocessing(actions, context)
    assert len(adapted) == 0