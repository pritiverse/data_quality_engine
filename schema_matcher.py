"""
schema_matcher.py — Match columns between two DataFrames using fuzzy name matching,
dtype compatibility, and distribution similarity (KS test).

Used to align schemas when the engine encounters a new dataset variant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
from scipy import stats as scipy_stats

from utils import ColumnMatch

logger = structlog.get_logger(__name__)


def match_schemas(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    min_composite_score: float = 0.4,
) -> list[ColumnMatch]:
    """
    Match columns from source_df to target_df.

    For each source column, finds the best-matching target column using:
        1. Levenshtein name similarity (via rapidfuzz)
        2. Dtype compatibility
        3. KS test distribution similarity (numeric columns)

    Args:
        source_df: Source DataFrame (columns to match from).
        target_df: Target DataFrame (columns to match to).
        min_composite_score: Minimum composite score to include a match.

    Returns:
        List of ColumnMatch sorted by composite_score descending.
    """
    try:
        from rapidfuzz.distance import Levenshtein
        from rapidfuzz import fuzz
        use_rapidfuzz = True
    except ImportError:
        use_rapidfuzz = False
        logger.warning("rapidfuzz not installed — using basic name matching")

    matches: list[ColumnMatch] = []

    for src_col in source_df.columns:
        best_match: ColumnMatch | None = None

        for tgt_col in target_df.columns:
            # ── Name similarity ───────────────────────────────────────────
            if use_rapidfuzz:
                from rapidfuzz import fuzz
                name_score = fuzz.token_sort_ratio(
                    src_col.lower(), tgt_col.lower()
                ) / 100.0
            else:
                name_score = _basic_name_similarity(src_col, tgt_col)

            # ── Dtype compatibility ───────────────────────────────────────
            src_numeric = pd.api.types.is_numeric_dtype(source_df[src_col])
            tgt_numeric = pd.api.types.is_numeric_dtype(target_df[tgt_col])
            type_score = 1.0 if src_numeric == tgt_numeric else 0.0

            # ── Distribution similarity (KS test, numeric only) ───────────
            dist_score = 0.5  # Neutral default
            if src_numeric and tgt_numeric:
                src_vals = source_df[src_col].dropna().values
                tgt_vals = target_df[tgt_col].dropna().values
                if len(src_vals) >= 5 and len(tgt_vals) >= 5:
                    ks_stat, p_value = scipy_stats.ks_2samp(src_vals, tgt_vals)
                    dist_score = float(p_value)  # High p → similar distributions

            # ── Composite score ───────────────────────────────────────────
            composite = (
                0.5 * name_score
                + 0.25 * type_score
                + 0.25 * dist_score
            )

            if composite < min_composite_score:
                continue

            candidate = ColumnMatch(
                source_col=src_col,
                target_col=tgt_col,
                name_score=round(name_score, 4),
                type_score=round(type_score, 4),
                dist_score=round(dist_score, 4),
                composite_score=round(composite, 4),
            )

            if best_match is None or candidate.composite_score > best_match.composite_score:
                best_match = candidate

        if best_match:
            matches.append(best_match)
            logger.debug(
                "column matched",
                source=best_match.source_col,
                target=best_match.target_col,
                score=best_match.composite_score,
            )

    matches.sort(key=lambda m: m.composite_score, reverse=True)
    logger.info("schema matching complete", n_matches=len(matches))
    return matches


def _basic_name_similarity(a: str, b: str) -> float:
    """
    Compute basic name similarity without rapidfuzz.

    Uses character overlap ratio as a fallback.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Similarity score in [0, 1].
    """
    a_norm = a.lower().replace("_", "").replace("-", "")
    b_norm = b.lower().replace("_", "").replace("-", "")

    if a_norm == b_norm:
        return 1.0

    # Longest common subsequence length / max length
    longer = max(len(a_norm), len(b_norm))
    if longer == 0:
        return 0.0

    # Count common characters (unordered)
    common = sum((min(a_norm.count(c), b_norm.count(c)) for c in set(a_norm)))
    return common / longer