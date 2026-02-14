"""
Pairwise cosine similarity computation within KMeans clusters.

For each cluster produced by the KMeans stage, computes all-pairs cosine
similarity, ranks documents according to a configurable strategy, and
outputs the maximum similarity score for each document along with its
most-similar neighbor.
"""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import cupy as cp
import numpy as np
import torch
from loguru import logger

from src.similarity.ranking import RankingStrategy
from src.utils.embedding_utils import get_array_from_df
from src.utils.io_utils import discover_centroid_partitions


def pairwise_cosine_similarity_batched(
    embeddings: torch.Tensor,
    batch_size: int = 1024,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Compute pairwise cosine similarity in batches to limit GPU memory.

    Uses an upper-triangular approach so each pair is only compared once.
    Memory requirement is O(N * B) instead of O(N^2).

    Args:
        embeddings: Normalized embedding tensor on GPU, shape (N, D).
        batch_size: Number of columns per batch in the similarity matrix.

    Returns:
        Tuple of (max_similarity, max_indices) cupy arrays, each of length N.
    """
    device = embeddings.device
    n = embeddings.shape[0]

    max_similarity = torch.zeros(n, dtype=torch.float32, device=device)
    max_indices = torch.zeros(n, dtype=torch.int64, device=device)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = embeddings[start:end]

        # Full similarity between all rows and the current batch columns
        sim_matrix = torch.mm(embeddings, batch.T)
        # Zero out lower triangle to avoid double-counting
        triu_matrix = torch.triu(sim_matrix, diagonal=1 - start)

        batch_max_vals, batch_max_idx = torch.max(triu_matrix, dim=0)
        max_similarity[start:end] = batch_max_vals
        max_indices[start:end] = batch_max_idx

    return cp.asarray(max_similarity), cp.asarray(max_indices)


class PairwiseSimilarity:
    """Compute pairwise cosine similarity within each KMeans cluster.

    Reads centroid-partitioned Parquet files from the KMeans output, computes
    pairwise similarity within each cluster, ranks documents, and writes
    per-cluster similarity results.

    Args:
        id_field: Column name for document IDs.
        embedding_field: Column name for embedding vectors.
        batch_size: Batch size for pairwise similarity computation.
        which_to_keep: Ranking strategy for duplicate selection.
            "hard" keeps outliers (farthest from centroid).
            "easy" keeps representatives (closest to centroid).
            "random" selects randomly.
        distance_metric: Distance metric used for ranking ("cosine" or "l2").
        random_seed: Random seed for the "random" ranking strategy.
        verbose: Enable verbose logging.
    """

    def __init__(
        self,
        id_field: str = "id",
        embedding_field: str = "embeddings",
        batch_size: int = 1024,
        which_to_keep: Literal["hard", "easy", "random"] = "hard",
        distance_metric: Literal["cosine", "l2"] = "cosine",
        random_seed: int = 42,
        verbose: bool = False,
    ):
        self.id_field = id_field
        self.embedding_field = embedding_field
        self.batch_size = batch_size
        self.which_to_keep = which_to_keep
        self.distance_metric = distance_metric
        self.random_seed = random_seed
        self.verbose = verbose

        # Build ranking strategy
        self.ranking_strategy = self._build_ranking_strategy()

    def _build_ranking_strategy(self) -> RankingStrategy:
        """Create a RankingStrategy based on configuration."""
        if self.which_to_keep == "random":
            return RankingStrategy.random(random_seed=self.random_seed)

        distance_col = (
            "cosine_dist_to_cent"
            if self.distance_metric == "cosine"
            else "l2_dist_to_cent"
        )
        # "hard" keeps outliers -> sort descending (ascending=False)
        # "easy" keeps centroid-proximate -> sort ascending (ascending=True)
        ascending = self.which_to_keep == "easy"
        return RankingStrategy.metadata_based(
            metadata_cols=[distance_col, self.id_field],
            ascending=[ascending, ascending],
        )

    def run(
        self,
        kmeans_output_path: str,
        output_path: str,
    ) -> dict[str, Any]:
        """Run pairwise similarity computation across all clusters.

        Args:
            kmeans_output_path: Path to KMeans centroid-partitioned output.
            output_path: Directory for per-cluster similarity results.

        Returns:
            Dictionary with timing and statistics.
        """
        import cudf

        os.makedirs(output_path, exist_ok=True)

        # Discover centroid partitions
        centroid_partitions = discover_centroid_partitions(kmeans_output_path)
        if not centroid_partitions:
            raise FileNotFoundError(
                f"No centroid partitions found in {kmeans_output_path}"
            )

        logger.info(
            f"Starting pairwise similarity: {len(centroid_partitions)} clusters, "
            f"batch_size={self.batch_size}, ranking={self.which_to_keep}"
        )
        t_start = time.perf_counter()

        total_documents = 0
        total_pairs = 0
        output_files: list[str] = []

        for cluster_id, files in sorted(centroid_partitions.items()):
            t_cluster = time.perf_counter()

            # Read cluster data
            dfs = [cudf.read_parquet(f) for f in files]
            cluster_df = cudf.concat(dfs, ignore_index=True)
            num_rows = len(cluster_df)
            total_documents += num_rows

            if num_rows <= 1:
                # Single-document cluster: no pairs to compute
                result = cudf.DataFrame({
                    "id": cluster_df[self.id_field],
                    "max_id": cluster_df[self.id_field],
                    "cosine_sim_score": cudf.Series([0.0], dtype="float32"),
                })
            else:
                # Rank the cluster
                cluster_df["_original_idx"] = cluster_df.index
                ranked_df = self.ranking_strategy.rank_cluster(cluster_df)
                reorder_indices = ranked_df["_original_idx"].to_arrow().to_pylist()
                ranked_df = ranked_df.drop(columns=["_original_idx"])

                # Extract and reorder embeddings
                embeddings = get_array_from_df(cluster_df, self.embedding_field)
                embeddings_tensor = torch.as_tensor(embeddings, device="cuda")
                embeddings_tensor = embeddings_tensor[reorder_indices]

                ids = ranked_df[self.id_field]

                # Compute pairwise similarity
                max_sim, max_idx = pairwise_cosine_similarity_batched(
                    embeddings_tensor, self.batch_size
                )
                max_ids = ids.iloc[max_idx].reset_index(drop=True)

                result = cudf.DataFrame({
                    "id": ids.reset_index(drop=True),
                    "max_id": max_ids,
                    "cosine_sim_score": max_sim,
                })
                total_pairs += num_rows

            # Write cluster results
            out_file = os.path.join(output_path, f"cluster_{cluster_id}.parquet")
            result.to_pandas().to_parquet(out_file, index=False, engine="pyarrow")
            output_files.append(out_file)

            if self.verbose:
                elapsed = time.perf_counter() - t_cluster
                logger.debug(
                    f"Cluster {cluster_id}: {num_rows} docs in {elapsed:.2f}s"
                )

        t_total = time.perf_counter() - t_start

        stats = {
            "num_clusters": len(centroid_partitions),
            "total_documents": total_documents,
            "total_time_s": round(t_total, 2),
            "output_files": len(output_files),
        }

        logger.success(
            f"Pairwise similarity complete: {total_documents:,} documents "
            f"across {len(centroid_partitions)} clusters in {t_total:.2f}s"
        )
        return stats
