"""
lineage_tracker.py — Track the full history of each repaired data cell.

Maintains a record for each modified cell, tracking its original value,
all repair candidates considered, the selected repair action, and whether
the repair was part of a propagation chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from utils import RepairAction, RepairCandidate


@dataclass
class LineageRecord:
    """Tracks the full history of a single cell's repair."""

    column: str
    index: int
    original_value: Any
    candidates: list[dict[str, Any]] = field(default_factory=list)
    selected_repair: dict[str, Any] | None = None
    final_value: Any = None
    is_propagated: bool = False
    history: list[str] = field(default_factory=list)


class LineageTracker:
    """
    Manages data lineage records for every repaired cell.

    Tracks original values, all repair candidates considered, the selected
    action, and any downstream propagation effects.
    """

    def __init__(self) -> None:
        # Key: (column, index)
        self._records: dict[tuple[str, int], LineageRecord] = {}

    def _get_or_create_record(
        self, column: str, index: int, original_value: Any
    ) -> LineageRecord:
        key = (column, index)
        if key not in self._records:
            self._records[key] = LineageRecord(
                column=column,
                index=index,
                original_value=original_value,
                final_value=original_value,
            )
            self._records[key].history.append(
                f"{datetime.now(timezone.utc).isoformat()}: Record created with original value '{original_value}'."
            )
        return self._records[key]

    def add_candidates(
        self,
        candidates: list[RepairCandidate],
        original_values: dict[int, Any],
    ) -> None:
        """
        Log all generated repair candidates for the affected cells.

        Args:
            candidates: List of RepairCandidate objects for a column.
            original_values: Dict of {index: original_value} for the cells.
        """
        if not candidates:
            return

        column = candidates[0].column
        for idx, original_val in original_values.items():
            record = self._get_or_create_record(column, idx, original_val)

            for cand in candidates:
                if idx in cand.repaired_values:
                    candidate_info = {
                        "method": cand.method,
                        "proposed_value": cand.repaired_values[idx],
                        "confidence": cand.confidence_score,
                        "is_eligible": cand.is_eligible,
                    }
                    record.candidates.append(candidate_info)

            record.history.append(
                f"{datetime.now(timezone.utc).isoformat()}: {len(candidates)} candidates logged."
            )

    def log_selected_repair(self, action: RepairAction) -> None:
        """
        Log the winning repair action for the affected cells.

        Args:
            action: The selected RepairAction.
        """
        for idx, new_val in action.new_values.items():
            original_val = action.old_values.get(idx)
            record = self._get_or_create_record(action.column, idx, original_val)

            record.selected_repair = {
                "method": action.method,
                "repaired_value": new_val,
                "confidence": action.confidence,
                "bandit_arm_id": action.bandit_arm_id,
            }
            record.final_value = new_val
            record.is_propagated = action.propagation_triggered

            record.history.append(
                f"{action.timestamp}: Selected repair '{action.method}' with value '{new_val}'."
            )

    def get_lineage(self, column: str, index: int) -> LineageRecord | None:
        """Retrieve the full lineage for a single cell."""
        return self._records.get((column, index))

    def get_all_records(self) -> list[LineageRecord]:
        """Return all tracked lineage records."""
        return list(self._records.values())