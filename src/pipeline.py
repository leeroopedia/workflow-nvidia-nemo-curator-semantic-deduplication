"""
End-to-end Semantic Deduplication Pipeline orchestrator.

Coordinates the three-stage workflow:
1. KMeans Clustering - Groups embeddings into clusters
2. Pairwise Similarity - Computes cosine similarity within clusters
3. Duplicate Identification - Flags documents above similarity threshold
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger

from src.clustering.kmeans import KMeansClustering
from src.dedup.identify_duplicates import DuplicateIdentifier
from src.similarity.pairwise import PairwiseSimilarity


@dataclass
class PipelineConfig:
    """Configuration for the semantic deduplication pipeline.

    Attributes:
        input_path: Path(s) to Parquet files containing embeddings.
        output_path: Base output directory.
        n_clusters: Number of KMeans clusters.
        id_field: Column name for document IDs.
        embedding_field: Column name for embedding vectors.
        eps: Epsilon threshold for duplicate detection (optional).
        which_to_keep: Ranking strategy ("hard", "easy", "random").
        distance_metric: Metric for ranking ("cosine" or "l2").
        max_iter: Maximum KMeans iterations.
        tol: KMeans convergence tolerance.
        random_state: Random seed.
        pairwise_batch_size: Batch size for similarity computation.
        metadata_fields: Additional columns to preserve.
        cache_path: Intermediate results directory (defaults to output_path).
        verbose: Enable verbose logging.
    """

    # Required
    input_path: str | list[str] = ""
    output_path: str = ""
    n_clusters: int = 1000

    # Data fields
    id_field: str = "id"
    embedding_field: str = "embeddings"

    # Duplicate detection
    eps: float | None = None

    # Ranking
    which_to_keep: Literal["hard", "easy", "random"] = "hard"
    distance_metric: Literal["cosine", "l2"] = "cosine"

    # KMeans parameters
    max_iter: int = 300
    tol: float = 1e-4
    random_state: int = 42
    oversampling_factor: float = 2.0
    max_samples_per_batch: int = 32768

    # Pairwise parameters
    pairwise_batch_size: int = 1024

    # Optional
    metadata_fields: list[str] = field(default_factory=list)
    cache_path: str | None = None
    verbose: bool = False


class SemanticDeduplicationPipeline:
    """Orchestrates the full semantic deduplication workflow.

    Runs three stages sequentially:
    1. KMeans clustering on embedding vectors
    2. Pairwise cosine similarity within each cluster
    3. Duplicate identification by epsilon threshold (optional)

    Args:
        config: Pipeline configuration.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.cache_path = config.cache_path or config.output_path

        # Derived paths
        self.kmeans_output_path = os.path.join(self.cache_path, "kmeans_results")
        self.pairwise_output_path = os.path.join(self.cache_path, "pairwise_results")
        self.duplicates_output_path = os.path.join(
            config.output_path, "duplicates"
        )

    def run(self) -> dict[str, Any]:
        """Execute the full pipeline.

        Returns:
            Dictionary with per-stage and overall statistics.
        """
        t_total_start = time.perf_counter()
        results: dict[str, Any] = {}

        self._log_config()

        # Stage 1: KMeans Clustering
        logger.info("=" * 60)
        logger.info("STAGE 1: KMeans Clustering")
        logger.info("=" * 60)
        kmeans = KMeansClustering(
            n_clusters=self.config.n_clusters,
            id_field=self.config.id_field,
            embedding_field=self.config.embedding_field,
            max_iter=self.config.max_iter,
            tol=self.config.tol,
            random_state=self.config.random_state,
            oversampling_factor=self.config.oversampling_factor,
            max_samples_per_batch=self.config.max_samples_per_batch,
            verbose=self.config.verbose,
        )
        results["kmeans"] = kmeans.run(
            input_path=self.config.input_path,
            output_path=self.kmeans_output_path,
            metadata_fields=self.config.metadata_fields,
        )

        # Stage 2: Pairwise Similarity
        logger.info("=" * 60)
        logger.info("STAGE 2: Pairwise Similarity")
        logger.info("=" * 60)
        pairwise = PairwiseSimilarity(
            id_field=self.config.id_field,
            embedding_field=self.config.embedding_field,
            batch_size=self.config.pairwise_batch_size,
            which_to_keep=self.config.which_to_keep,
            distance_metric=self.config.distance_metric,
            random_seed=self.config.random_state,
            verbose=self.config.verbose,
        )
        results["pairwise"] = pairwise.run(
            kmeans_output_path=self.kmeans_output_path,
            output_path=self.pairwise_output_path,
        )

        # Stage 3: Duplicate Identification (optional)
        if self.config.eps is not None:
            logger.info("=" * 60)
            logger.info("STAGE 3: Duplicate Identification")
            logger.info("=" * 60)
            dedup = DuplicateIdentifier(
                eps=self.config.eps,
                verbose=self.config.verbose,
            )
            results["duplicates"] = dedup.run(
                pairwise_output_path=self.pairwise_output_path,
                output_path=self.duplicates_output_path,
            )
        else:
            logger.info(
                "Skipping duplicate identification (no eps threshold provided). "
                "Pairwise scores are available at: "
                f"{self.pairwise_output_path}"
            )

        t_total = time.perf_counter() - t_total_start
        results["total_time_s"] = round(t_total, 2)

        self._log_summary(results)
        return results

    def _log_config(self) -> None:
        """Log the pipeline configuration."""
        cfg = self.config
        logger.info("=" * 60)
        logger.info("SEMANTIC DEDUPLICATION PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Input path:        {cfg.input_path}")
        logger.info(f"Output path:       {cfg.output_path}")
        logger.info(f"Cache path:        {self.cache_path}")
        logger.info(f"Clusters:          {cfg.n_clusters}")
        logger.info(f"ID field:          {cfg.id_field}")
        logger.info(f"Embedding field:   {cfg.embedding_field}")
        logger.info(f"Distance metric:   {cfg.distance_metric}")
        logger.info(f"Which to keep:     {cfg.which_to_keep}")
        logger.info(f"Batch size:        {cfg.pairwise_batch_size}")
        if cfg.eps is not None:
            logger.info(f"Epsilon:           {cfg.eps}")
        else:
            logger.info("Epsilon:           None (scores only)")
        logger.info("=" * 60)

    @staticmethod
    def _log_summary(results: dict[str, Any]) -> None:
        """Log the pipeline summary."""
        logger.success("=" * 60)
        logger.success("PIPELINE COMPLETE")
        logger.success("=" * 60)
        if "kmeans" in results:
            logger.info(
                f"KMeans:   {results['kmeans']['num_documents']:,} docs "
                f"-> {results['kmeans']['n_clusters']} clusters "
                f"({results['kmeans']['fit_time_s']}s)"
            )
        if "pairwise" in results:
            logger.info(
                f"Pairwise: {results['pairwise']['total_documents']:,} docs "
                f"across {results['pairwise']['num_clusters']} clusters "
                f"({results['pairwise']['total_time_s']}s)"
            )
        if "duplicates" in results:
            logger.info(
                f"Duplicates: {results['duplicates']['num_duplicates']:,} "
                f"(eps={results['duplicates']['eps']}, "
                f"{results['duplicates']['total_time_s']}s)"
            )
        logger.success(f"Total time: {results['total_time_s']}s")
        logger.success("=" * 60)
