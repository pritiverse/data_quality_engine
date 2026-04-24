from __future__ import annotations
import json
from pathlib import Path

KB_PATH = Path("outputs/knowledge_base.json")

def store_knowledge(fingerprint_hash: str, best_pipeline_id: str, model_type: str, score: float) -> None:
    KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if KB_PATH.exists():
        data = json.loads(KB_PATH.read_text())
        
    data[fingerprint_hash] = {
        "best_pipeline": best_pipeline_id,
        "model": model_type,
        "score": score
    }
    KB_PATH.write_text(json.dumps(data, indent=2))