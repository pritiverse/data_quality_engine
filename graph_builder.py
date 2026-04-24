"""
graph_builder.py — Build a weighted column dependency graph using Pearson correlation
and optional mutual information.

The graph informs graph-propagation repair candidates and downstream re-scoring
after a repair is applied (Claim 2 — Dependency-Aware Repair Propagation).
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import structlog

from config import config

logger = structlog.get_logger(__name__)


@dataclass
class DependencyGraph:
    """
    Wrapper around a NetworkX DiGraph representing column dependencies.

    Attributes:
        graph: Directed graph where edge weight = correlation strength.
        column_dtypes: Dict mapping column name → semantic dtype string.
    """
    graph: nx.DiGraph
    column_dtypes: dict[str, str]

    def get_downstream_columns(self, col: str) -> list[tuple[str, float]]:
        """
        Return columns that depend on (are downstream of) the given column.

        Sorted by edge weight descending.

        Args:
            col: Source column name.

        Returns:
            List of (column_name, edge_weight) tuples.
        """
        if col not in self.graph:
            return []
        downstream = [
            (target, data.get("weight", 0.0))
            for _, target, data in self.graph.out_edges(col, data=True)
        ]
        return sorted(downstream, key=lambda x: x[1], reverse=True)

    def get_neighbors(self, col: str, min_weight: float = 0.0) -> list[tuple[str, float]]:
        """
        Return all graph neighbours of a column (both in and out edges).

        Args:
            col: Column name.
            min_weight: Minimum edge weight to include.

        Returns:
            List of (neighbour_col, weight) tuples.
        """
        if col not in self.graph:
            return []
        neighbors = set()
        for _, target, data in self.graph.out_edges(col, data=True):
            w = data.get("weight", 0.0)
            if w >= min_weight:
                neighbors.add((target, w))
        for source, _, data in self.graph.in_edges(col, data=True):
            w = data.get("weight", 0.0)
            if w >= min_weight:
                neighbors.add((source, w))
        return sorted(neighbors, key=lambda x: x[1], reverse=True)

    def has_edge(self, source: str, target: str) -> bool:
        """Check if a directed edge exists between two columns."""
        return self.graph.has_edge(source, target)

    def edge_weight(self, source: str, target: str) -> float:
        """Return the weight of an edge, or 0.0 if it does not exist."""
        if self.graph.has_edge(source, target):
            return self.graph[source][target].get("weight", 0.0)
        return 0.0


def build_dependency_graph(
    df: pd.DataFrame,
    column_dtypes: dict[str, str],
    use_mutual_info: bool = False,
) -> DependencyGraph:
    """
    Build a weighted directed dependency graph from a DataFrame.

    Edges are created for column pairs whose Pearson correlation (numeric–numeric)
    or mutual information (categorical–numeric) exceeds the configured thresholds.

    Edge direction: higher-cardinality / independent column → dependent column.
    For symmetric Pearson, both directions are added.

    Args:
        df: Input DataFrame (should have NaN values already present — graph is
            built from non-null pairs using pairwise complete observations).
        column_dtypes: Dict mapping column name → semantic dtype string.
        use_mutual_info: If True, also compute mutual information for
            categorical–numeric column pairs.

    Returns:
        DependencyGraph instance.
    """
    graph = nx.DiGraph()
    numeric_cols = [
        c for c in df.columns
        if column_dtypes.get(c) in ("numeric-continuous", "numeric-discrete")
    ]
    categorical_cols = [
        c for c in df.columns
        if column_dtypes.get(c) in ("categorical-low", "categorical-high")
    ]

    for col in df.columns:
        graph.add_node(col, dtype=column_dtypes.get(col, "unknown"))

    # ── Pearson correlation for numeric–numeric pairs ─────────────────────
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(method="pearson", min_periods=10)
        n = len(numeric_cols)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                col_i = numeric_cols[i]
                col_j = numeric_cols[j]
                r = corr_matrix.iloc[i, j]
                if np.isnan(r):
                    continue
                abs_r = abs(r)
                if abs_r >= config.correlation_threshold:
                    graph.add_edge(
                        col_i,
                        col_j,
                        weight=round(abs_r, 4),
                        edge_type="pearson",
                        correlation=round(r, 4),
                    )
                    logger.debug(
                        "graph edge added (pearson)",
                        source=col_i,
                        target=col_j,
                        weight=round(abs_r, 4),
                    )

    # ── Mutual information for categorical–numeric pairs ──────────────────
    if use_mutual_info and categorical_cols and numeric_cols:
        _add_mi_edges(df, graph, categorical_cols, numeric_cols, column_dtypes)

    logger.info(
        "dependency graph built",
        n_nodes=graph.number_of_nodes(),
        n_edges=graph.number_of_edges(),
        numeric_cols=len(numeric_cols),
        categorical_cols=len(categorical_cols),
    )

    return DependencyGraph(graph=graph, column_dtypes=column_dtypes)


def _add_mi_edges(
    df: pd.DataFrame,
    graph: nx.DiGraph,
    categorical_cols: list[str],
    numeric_cols: list[str],
    column_dtypes: dict[str, str],
) -> None:
    """
    Compute mutual information between categorical and numeric columns,
    adding edges to the graph where MI exceeds the configured threshold.

    Args:
        df: Input DataFrame.
        graph: Graph to mutate (in-place).
        categorical_cols: List of categorical column names.
        numeric_cols: List of numeric column names.
        column_dtypes: Column dtype map.
    """
    try:
        from sklearn.feature_selection import mutual_info_classif
        from sklearn.preprocessing import LabelEncoder
    except ImportError:
        logger.warning("sklearn not available for mutual information edges")
        return

    for cat_col in categorical_cols:
        complete_mask = df[cat_col].notna() & df[numeric_cols].notna().all(axis=1)
        X = df.loc[complete_mask, numeric_cols]
        y_raw = df.loc[complete_mask, cat_col]

        if len(X) < 20:
            continue

        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))

        try:
            mi_scores = mutual_info_classif(X, y, discrete_features=False, random_state=config.random_state)
        except Exception as e:
            logger.debug("MI computation failed", column=cat_col, error=str(e))
            continue

        for num_col, mi in zip(numeric_cols, mi_scores):
            if mi >= config.mi_threshold:
                graph.add_edge(
                    num_col,
                    cat_col,
                    weight=round(float(mi), 4),
                    edge_type="mutual_info",
                    mi_score=round(float(mi), 4),
                )
                logger.debug(
                    "graph edge added (MI)",
                    source=num_col,
                    target=cat_col,
                    weight=round(float(mi), 4),
                )