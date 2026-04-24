"""
data_ingestion.py — Data Ingestion Layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import structlog

from utils import classify_column_type

logger = structlog.get_logger(__name__)


@dataclass
class DatasetSchema:
    columns: list[str]
    dtypes: dict[str, str]
    target_column: str | None


def ingest_data(file_path: str, target_col: str | None = None) -> tuple[pd.DataFrame, DatasetSchema]:
    """
    Load data and infer schema + target column.
    """
    path = Path(file_path)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    dtypes = {col: classify_column_type(df[col]) for col in df.columns}

    inferred_target = target_col
    if not inferred_target:
        # Heuristic: look for low cardinality categorical or continuous numeric as the last column
        potential_targets = [c for c, d in dtypes.items() if d in ("categorical-low", "numeric-continuous")]
        inferred_target = potential_targets[-1] if potential_targets else df.columns[-1]

    schema = DatasetSchema(
        columns=list(df.columns),
        dtypes=dtypes,
        target_column=inferred_target if inferred_target in df.columns else None
    )
    
    logger.info("data ingested", shape=df.shape, target=schema.target_column)
    return df, schema