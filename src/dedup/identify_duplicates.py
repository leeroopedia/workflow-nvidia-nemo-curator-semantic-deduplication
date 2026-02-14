"""
Duplicate identification based on pairwise similarity scores and epsilon threshold.

Reads per-cluster similarity results, filters document pairs whose cosine
similarity exceeds (1 - epsilon), and outputs the IDs of documents to remove.
"""

from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
from loguru import logger

from src.utils.io_utils import discover_parquet_files


class DuplicateIdentifier:
    """Identify semantically duplicate documents using an epsilon threshold.

    For each document pair where cosine_sim_score >= (1 - eps), the
    lower-ranked document (determined by the pairwise stage's ranking
    strategy) is marked for removal.

    Args:
        eps: Maximum distance for two documents to be considered duplicates.
            A smaller epsilon is stricter (requires higher similarity).
            Typical values range from 0.01 to 0.1.
        verbose: Enable verbose logging.
    """

    def __init__(
        self,
        eps: float,
        verbose: bool = False,
    ):
        if eps <= 0 or eps >= 1:
            raise ValueError(f"eps must be in (0, 1), got {eps}")
        self.eps = eps
        self.verbose = verbose
        self.similarity_threshold = 1.0 - eps

    def run(
        self,
        pairwise_output_path: str,
        output_path: str,
    ) -> dict[str, Any]:
        """Identify duplicates from pairwise similarity results.

        Args:
            pairwise_output_path: Directory containing per-cluster
                similarity Parquet files from the pairwise stage.
            output_path: Directory to write duplicate ID files.

        Returns:
            Dictionary with duplicate counts and timing.
        """
        os.makedirs(output_path, exist_ok=True)

        files = discover_parquet_files(pairwise_output_path)
        if not files:
            raise FileNotFoundError(
                f"No Parquet files found in {pairwise_output_path}"
            )

        logger.info(
            f"Identifying duplicates: eps={self.eps} "
            f"(similarity threshold >= {self.similarity_threshold:.4f}), "
            f"{len(files)} cluster files"
        )
        t_start = time.perf_counter()

        # Read all cluster files, filtering for high-similarity pairs
        duplicate_dfs: list[pd.DataFrame] = []
        for f in files:
            df = pd.read_parquet(
                f,
                columns=["id"],
                filters=[("cosine_sim_score", ">=", self.similarity_threshold)],
                engine="pyarrow",
            )
            if len(df) > 0:
                duplicate_dfs.append(df)

        if duplicate_dfs:
            all_duplicates = pd.concat(duplicate_dfs, ignore_index=True)
            all_duplicates.sort_values("id", inplace=True)
            all_duplicates.drop_duplicates(subset=["id"], inplace=True)
        else:
            all_duplicates = pd.DataFrame(columns=["id"])

        num_duplicates = len(all_duplicates)

        # Write output
        output_file = os.path.join(output_path, "duplicate_ids.parquet")
        all_duplicates.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            row_group_size=max(1, num_duplicates // 10),
        )

        t_total = time.perf_counter() - t_start

        stats = {
            "num_duplicates": num_duplicates,
            "eps": self.eps,
            "similarity_threshold": self.similarity_threshold,
            "total_time_s": round(t_total, 2),
            "output_file": output_file,
        }

        if num_duplicates > 0:
            logger.success(
                f"Found {num_duplicates:,} duplicate documents "
                f"(threshold >= {self.similarity_threshold:.4f}) in {t_total:.2f}s"
            )
        else:
            logger.info(
                f"No duplicates found with threshold >= "
                f"{self.similarity_threshold:.4f}"
            )

        return stats
