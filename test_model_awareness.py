from model_registry import get_model_context

def test_svm_needs_scaling():
    context = get_model_context("svm")
    assert context["needs_scaling"] is True
    assert context["handles_missing"] is False