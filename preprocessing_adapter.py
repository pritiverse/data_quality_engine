from __future__ import annotations
import structlog

logger = structlog.get_logger(__name__)

def adapt_preprocessing(actions: list, model_context: dict) -> list:
    """
    Modifies the preprocessing recommendations based on the specific model profile.
    """
    adapted_actions = []
    for action in actions:
        if action.action == "scale" and not model_context.get("needs_scaling", True):
            logger.info("skipping scaling due to model context", model=model_context["model_type"])
            continue
        if action.action == "encode":
            action.parameters["method"] = model_context.get("prefers_encoding", "onehot")
        adapted_actions.append(action)
    return adapted_actions