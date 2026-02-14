"""
Configurable ranking strategies for document ordering within clusters.

The ranking determines which document survives when duplicates are found:
- "hard": Keeps the document farthest from the centroid (the outlier).
- "easy": Keeps the document closest to the centroid (the representative).
- "random": Selects randomly.
- Custom: Sort by arbitrary metadata columns with user-specified ordering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import cudf


class RankingStrategy:
    """Flexible ranking strategy for ordering documents within a cluster.

    Documents are ranked before pairwise similarity computation. The ranking
    order determines which document in a duplicate pair is kept: the
    higher-ranked document survives.

    Args:
        metadata_cols: Column names to sort by, in priority order.
        ascending: Sort order for each column (single bool or per-column list).
        strategy: "sort" for metadata-based ranking, "random" for random.
        random_seed: Seed for reproducibility when strategy is "random".
    """

    def __init__(
        self,
        metadata_cols: list[str],
        ascending: list[bool] | bool = True,
        strategy: Literal["sort", "random"] = "sort",
        random_seed: int = 42,
    ):
        self.metadata_cols = metadata_cols
        self.strategy = strategy
        self.random_seed = random_seed

        if isinstance(ascending, bool):
            self.ascending = [ascending] * len(metadata_cols)
        else:
            if len(ascending) != len(metadata_cols):
                raise ValueError(
                    f"Length of ascending ({len(ascending)}) must match "
                    f"metadata_cols ({len(metadata_cols)})"
                )
            self.ascending = ascending

    def rank_cluster(self, cluster_df: "cudf.DataFrame") -> "cudf.DataFrame":
        """Rank documents within a cluster according to the strategy.

        Args:
            cluster_df: cuDF DataFrame representing one cluster's data.

        Returns:
            Reordered DataFrame.
        """
        if self.strategy == "random":
            return cluster_df.sample(
                frac=1, random_state=self.random_seed, ignore_index=True
            )

        if self.strategy == "sort":
            missing = [c for c in self.metadata_cols if c not in cluster_df.columns]
            if missing:
                raise ValueError(
                    f"Required columns {missing} not found. "
                    f"Available: {list(cluster_df.columns)}"
                )
            return cluster_df.sort_values(
                by=self.metadata_cols,
                ascending=self.ascending,
                ignore_index=True,
            )

        raise ValueError(f"Unknown strategy: {self.strategy}")

    @classmethod
    def metadata_based(
        cls,
        metadata_cols: list[str],
        ascending: list[bool] | bool = True,
        random_seed: int = 42,
    ) -> RankingStrategy:
        """Create a metadata-based ranking strategy.

        Args:
            metadata_cols: Columns to sort by, in priority order.
            ascending: Sort order per column.
            random_seed: Random seed.

        Returns:
            Configured RankingStrategy.
        """
        return cls(
            metadata_cols=metadata_cols,
            ascending=ascending,
            strategy="sort",
            random_seed=random_seed,
        )

    @classmethod
    def random(cls, random_seed: int = 42) -> RankingStrategy:
        """Create a random ranking strategy.

        Args:
            random_seed: Random seed for reproducibility.

        Returns:
            Configured RankingStrategy.
        """
        return cls(metadata_cols=[], strategy="random", random_seed=random_seed)
