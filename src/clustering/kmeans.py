"""
GPU-accelerated KMeans clustering for document embeddings.

Clusters pre-computed embedding vectors using RAPIDS cuML KMeans,
then writes the results partitioned by centroid assignment.
Each partition contains documents whose embeddings are geometrically
close in the embedding space.
"""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import cupy as cp
import numpy as np
import torch
from loguru import logger

from src.utils.embedding_utils import get_array_from_df, normalize_embeddings
from src.utils.io_utils import discover_parquet_files


# Column names for distance metrics
L2_DIST_COL = "l2_dist_to_cent"
COSINE_DIST_COL = "cosine_dist_to_cent"


class KMeansClustering:
    """GPU-accelerated KMeans clustering for embedding vectors.

    Reads Parquet files containing document IDs and embedding vectors,
    performs distributed KMeans clustering using RAPIDS cuML, and writes
    the data partitioned by centroid assignment.

    Args:
        n_clusters: Number of clusters to create.
        id_field: Column name for document IDs.
        embedding_field: Column name for embedding vectors.
        max_iter: Maximum KMeans iterations.
        tol: Convergence tolerance.
        random_state: Random seed for reproducibility.
        init: Initialization method ("k-means||" or "random").
        oversampling_factor: Oversampling factor for scalable k-means++.
        max_samples_per_batch: Max samples per batch in distance computation.
        verbose: Enable verbose logging.
    """

    def __init__(
        self,
        n_clusters: int,
        id_field: str = "id",
        embedding_field: str = "embeddings",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
        init: Literal["k-means||", "random"] = "k-means||",
        oversampling_factor: float = 2.0,
        max_samples_per_batch: int = 32768,
        verbose: bool = False,
    ):
        self.n_clusters = n_clusters
        self.id_field = id_field
        self.embedding_field = embedding_field
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init = init
        self.oversampling_factor = oversampling_factor
        self.max_samples_per_batch = max_samples_per_batch
        self.verbose = verbose

        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        if n_clusters < 1000:
            logger.warning(
                f"n_clusters={n_clusters} is below the recommended minimum of 1000. "
                "For large datasets, this may cause out-of-memory errors since each "
                "cluster must fit in GPU memory."
            )

    def run(
        self,
        input_path: str | list[str],
        output_path: str,
        metadata_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run KMeans clustering on embedding files.

        Args:
            input_path: Path(s) to directories containing Parquet embedding files.
            output_path: Directory for centroid-partitioned output.
            metadata_fields: Additional columns to preserve in output.

        Returns:
            Dictionary with timing and cluster statistics.
        """
        import cudf

        metadata_fields = metadata_fields or []
        columns_to_read = [self.id_field, self.embedding_field] + metadata_fields

        # Discover input files
        files = discover_parquet_files(input_path)
        if not files:
            raise FileNotFoundError(f"No Parquet files found in {input_path}")

        logger.info(
            f"Starting KMeans clustering: {len(files)} files, "
            f"n_clusters={self.n_clusters}"
        )
        t_start = time.perf_counter()

        # Read all embedding data
        logger.info("Reading embedding data...")
        t_read_start = time.perf_counter()
        dfs = []
        for f in files:
            df = cudf.read_parquet(f, columns=columns_to_read)
            dfs.append(df)
        combined_df = cudf.concat(dfs, ignore_index=True)
        num_documents = len(combined_df)
        t_read = time.perf_counter() - t_read_start
        logger.info(f"Read {num_documents:,} documents in {t_read:.2f}s")

        # Extract and normalize embeddings
        embeddings = get_array_from_df(combined_df, self.embedding_field)
        tensor = torch.as_tensor(embeddings, device="cuda")
        normalized = tensor / torch.norm(tensor, dim=1, keepdim=True).clamp(min=1e-12)
        embeddings_cp = cp.asarray(normalized)

        # Fit KMeans
        logger.info(f"Fitting KMeans with {self.n_clusters} clusters...")
        t_fit_start = time.perf_counter()
        from cuml.cluster import KMeans as cumlKMeans

        kmeans = cumlKMeans(
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            init=self.init,
            oversampling_factor=self.oversampling_factor,
            max_samples_per_batch=self.max_samples_per_batch,
            output_type="cupy",
            verbose=self.verbose,
        )
        labels = kmeans.fit_predict(embeddings_cp).astype(cp.int32)
        t_fit = time.perf_counter() - t_fit_start
        logger.info(f"KMeans fit completed in {t_fit:.2f}s")

        # Assign centroid labels and distances
        combined_df["centroid"] = labels
        combined_df = self._assign_distances(
            combined_df, embeddings_cp, kmeans.cluster_centers_
        )

        # Write partitioned output
        logger.info(f"Writing centroid-partitioned output to {output_path}")
        t_write_start = time.perf_counter()
        os.makedirs(output_path, exist_ok=True)
        combined_df.to_pandas().to_parquet(
            output_path,
            partition_cols=["centroid"],
            index=False,
            engine="pyarrow",
        )
        t_write = time.perf_counter() - t_write_start
        logger.info(f"Write completed in {t_write:.2f}s")

        t_total = time.perf_counter() - t_start

        # Compute cluster size statistics
        cluster_sizes = cp.bincount(labels, minlength=self.n_clusters)
        stats = {
            "num_documents": num_documents,
            "n_clusters": self.n_clusters,
            "read_time_s": round(t_read, 2),
            "fit_time_s": round(t_fit, 2),
            "write_time_s": round(t_write, 2),
            "total_time_s": round(t_total, 2),
            "min_cluster_size": int(cluster_sizes.min()),
            "max_cluster_size": int(cluster_sizes.max()),
            "mean_cluster_size": float(cluster_sizes.mean()),
        }

        logger.success(
            f"KMeans clustering complete: {num_documents:,} documents -> "
            f"{self.n_clusters} clusters in {t_total:.2f}s"
        )
        return stats

    @staticmethod
    def _assign_distances(
        df: Any,
        embeddings: "cp.ndarray",
        centroids: "cp.ndarray",
    ) -> Any:
        """Compute L2 and cosine distances from each embedding to its centroid.

        Args:
            df: cuDF DataFrame with a 'centroid' column.
            embeddings: Normalized embedding array (N, D).
            centroids: Cluster center array (K, D).

        Returns:
            DataFrame with added distance columns.
        """
        centroid_assignments = df["centroid"].values

        # L2 distance
        diffs = embeddings - centroids[centroid_assignments]
        df[L2_DIST_COL] = cp.sqrt(cp.sum(diffs ** 2, axis=1))

        # Cosine distance (using normalized centroids)
        norm_centroids = centroids / cp.linalg.norm(
            centroids, axis=1, keepdims=True
        ).clip(min=1e-12)
        cosine_sim = cp.sum(embeddings * norm_centroids[centroid_assignments], axis=1)
        df[COSINE_DIST_COL] = 1.0 - cosine_sim

        return df
