"""
meta_learning.py — Stores patterns across datasets to recommend best starts.
"""

from __future__ import annotations

import json
from pathlib import Path
import structlog

from evaluation_engine import PipelineEvaluation

logger = structlog.get_logger(__name__)


def store_learning(fingerprint: str, best_eval: PipelineEvaluation, path: str = "meta_learning.json") -> None:
    """
    Stores dataset fingerprint and winning pipeline stats.
    """
    store_path = Path(path)
    data = {}
    
    if store_path.exists():
        data = json.loads(store_path.read_text())
        
    data[fingerprint] = {
        "best_pipeline_id": best_eval.pipeline_id,
        "metrics": best_eval.metrics
    }
    
    store_path.write_text(json.dumps(data, indent=2))
    logger.info("meta-learning record saved", fingerprint=fingerprint)