"""
model_persistence.py — Versioned model registry using joblib.

Tracks trained models by (column, version_hash). Stale models are flagged
by the feedback drift detector and raise StaleModelError on load.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import structlog

from config import config
from utils import StaleModelError, compute_dataset_hash

logger = structlog.get_logger(__name__)


@dataclass
class ModelEntry:
    """Registry entry for a single saved model."""
    column: str
    version_hash: str
    method: str                 # 'rf_regressor' | 'rf_classifier'
    file_path: str
    trained_at: str
    metrics: dict
    is_stale: bool = False


class ModelRegistry:
    """
    Versioned registry of trained imputation models.

    Models are identified by (column, version_hash). The registry index
    is persisted as a JSON file alongside the model files.

    Usage:
        registry = ModelRegistry()
        registry.save(column="age", model=fitted_rf, metadata={...}, dataset_hash="abc123")
        model = registry.load(column="age", dataset_hash="abc123")
    """

    def __init__(self, output_dir: Path | None = None, index_path: Path | None = None):
        self.output_dir = Path(output_dir or config.model_output_dir)
        self.index_path = Path(index_path or config.registry_index_path)
        self._entries: dict[str, ModelEntry] = {}
        self._load_index()

    def _load_index(self) -> None:
        """Load the registry index from disk if it exists."""
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text())
            for key, entry_dict in data.items():
                self._entries[key] = ModelEntry(**entry_dict)
            logger.info("model registry loaded", n_models=len(self._entries))

    def _save_index(self) -> None:
        """Persist the registry index to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {key: asdict(entry) for key, entry in self._entries.items()}
        self.index_path.write_text(json.dumps(data, indent=2))

    def _entry_key(self, column: str, version_hash: str) -> str:
        return f"{column}__{version_hash}"

    def save(
        self,
        column: str,
        model: Any,
        metadata: dict,
        dataset_hash: str,
    ) -> str:
        """
        Save a trained model to disk and register it.

        Args:
            column: Column name the model was trained for.
            model: Fitted sklearn estimator.
            metadata: Dict with at least 'method' and 'metrics' keys.
            dataset_hash: Dataset fingerprint for versioning.

        Returns:
            Registry key string.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        method = metadata.get("method", "unknown")
        file_name = f"{column}__{dataset_hash}__{method}.joblib"
        file_path = self.output_dir / file_name

        joblib.dump(model, file_path)

        entry = ModelEntry(
            column=column,
            version_hash=dataset_hash,
            method=method,
            file_path=str(file_path),
            trained_at=datetime.now(timezone.utc).isoformat(),
            metrics=metadata.get("metrics", {}),
            is_stale=False,
        )

        key = self._entry_key(column, dataset_hash)
        self._entries[key] = entry
        self._save_index()

        logger.info("model saved", column=column, hash=dataset_hash, path=str(file_path))
        return key

    def load(self, column: str, dataset_hash: str) -> Any:
        """
        Load a model from the registry.

        Args:
            column: Column name.
            dataset_hash: Dataset fingerprint.

        Returns:
            Fitted sklearn estimator.

        Raises:
            StaleModelError: If model has been invalidated by drift detection.
            KeyError: If no model found for this (column, hash) pair.
        """
        key = self._entry_key(column, dataset_hash)
        entry = self._entries.get(key)

        if entry is None:
            raise KeyError(f"No model found for column='{column}', hash='{dataset_hash}'")

        if entry.is_stale:
            raise StaleModelError(
                f"Model for column='{column}' is stale (flagged by drift detector). "
                f"Please retrain by re-running the repair pipeline."
            )

        model = joblib.load(entry.file_path)
        logger.info("model loaded", column=column, hash=dataset_hash)
        return model

    def load_latest(self, column: str) -> Any:
        """
        Load the most recently trained non-stale model for a column.

        Args:
            column: Column name.

        Returns:
            Fitted sklearn estimator.

        Raises:
            StaleModelError: If the latest model is stale.
            KeyError: If no model exists for this column.
        """
        col_entries = [
            (k, e) for k, e in self._entries.items()
            if e.column == column
        ]
        if not col_entries:
            raise KeyError(f"No models found for column='{column}'")

        # Sort by trained_at descending
        col_entries.sort(key=lambda x: x[1].trained_at, reverse=True)
        latest_key, latest_entry = col_entries[0]

        if latest_entry.is_stale:
            raise StaleModelError(
                f"Latest model for column='{column}' is stale. Retrain required."
            )

        return self.load(column, latest_entry.version_hash)

    def invalidate(self, column: str) -> int:
        """
        Mark all models for a column as stale.

        Called by feedback_logger when PSI drift is detected.

        Args:
            column: Column name.

        Returns:
            Number of models invalidated.
        """
        count = 0
        for key, entry in self._entries.items():
            if entry.column == column and not entry.is_stale:
                entry.is_stale = True
                count += 1

        if count > 0:
            self._save_index()
            logger.warning("models invalidated", column=column, n_invalidated=count)

        return count

    def list_models(self, include_stale: bool = False) -> list[ModelEntry]:
        """
        List all registered models.

        Args:
            include_stale: If False, exclude stale models.

        Returns:
            List of ModelEntry objects.
        """
        entries = list(self._entries.values())
        if not include_stale:
            entries = [e for e in entries if not e.is_stale]
        return entries

    def get_entry(self, column: str, dataset_hash: str) -> ModelEntry | None:
        """Return the registry entry for a specific model, or None."""
        return self._entries.get(self._entry_key(column, dataset_hash))