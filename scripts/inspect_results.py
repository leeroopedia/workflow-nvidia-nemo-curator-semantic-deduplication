#!/usr/bin/env python3
"""
Inspect semantic deduplication pipeline results.

Reads output files from the pipeline and displays statistics about
clusters, similarity scores, and identified duplicates.

Usage:
    python scripts/inspect_results.py --output-path ./output
    python scripts/inspect_results.py --output-path ./output --show-duplicates
    python scripts/inspect_results.py --help
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from loguru import logger


def inspect_kmeans(kmeans_path: str) -> None:
    """Display KMeans clustering statistics."""
    path = Path(kmeans_path)
    if not path.exists():
        logger.warning(f"KMeans output not found: {kmeans_path}")
        return

    centroid_dirs = sorted(
        d for d in path.iterdir() if d.is_dir() and d.name.startswith("centroid=")
    )
    logger.info(f"KMeans results: {len(centroid_dirs)} clusters")

    cluster_sizes = []
    for d in centroid_dirs:
        files = list(d.rglob("*.parquet"))
        total_rows = sum(
            pd.read_parquet(f, columns=["id"]).shape[0] for f in files if f.exists()
        )
        cluster_sizes.append(total_rows)

    if cluster_sizes:
        sizes = pd.Series(cluster_sizes)
        logger.info(f"  Total documents: {sizes.sum():,}")
        logger.info(f"  Cluster sizes: min={sizes.min()}, max={sizes.max()}, "
                     f"mean={sizes.mean():.1f}, median={sizes.median():.1f}")


def inspect_pairwise(pairwise_path: str) -> None:
    """Display pairwise similarity statistics."""
    path = Path(pairwise_path)
    if not path.exists():
        logger.warning(f"Pairwise output not found: {pairwise_path}")
        return

    files = sorted(path.glob("*.parquet"))
    logger.info(f"Pairwise results: {len(files)} cluster files")

    all_scores = []
    for f in files:
        df = pd.read_parquet(f, columns=["cosine_sim_score"])
        all_scores.append(df["cosine_sim_score"])

    if all_scores:
        scores = pd.concat(all_scores)
        logger.info(f"  Total document pairs: {len(scores):,}")
        logger.info(f"  Similarity scores: min={scores.min():.4f}, "
                     f"max={scores.max():.4f}, mean={scores.mean():.4f}")

        # Distribution of scores
        for threshold in [0.9, 0.95, 0.99]:
            count = (scores >= threshold).sum()
            logger.info(f"  Pairs with sim >= {threshold}: {count:,}")


def inspect_duplicates(duplicates_path: str, show_ids: bool = False) -> None:
    """Display duplicate identification results."""
    path = Path(duplicates_path)
    if not path.exists():
        logger.warning(f"Duplicates output not found: {duplicates_path}")
        return

    files = sorted(path.glob("*.parquet"))
    if not files:
        logger.info("No duplicate files found")
        return

    dfs = [pd.read_parquet(f) for f in files]
    all_ids = pd.concat(dfs, ignore_index=True)
    logger.info(f"Duplicate IDs: {len(all_ids):,} documents flagged for removal")

    if show_ids and len(all_ids) > 0:
        sample = all_ids.head(20)
        logger.info(f"  Sample IDs (first 20): {sample['id'].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-path", type=str, required=True,
        help="Base output directory from pipeline run",
    )
    parser.add_argument(
        "--show-duplicates", action="store_true",
        help="Show sample duplicate IDs",
    )
    args = parser.parse_args()

    base = Path(args.output_path)

    # Check for summary
    summary_file = base / "pipeline_summary.json"
    if summary_file.exists():
        with open(summary_file) as f:
            summary = json.load(f)
        logger.info(f"Pipeline summary: {json.dumps(summary, indent=2)}")

    inspect_kmeans(str(base / "kmeans_results"))
    inspect_pairwise(str(base / "pairwise_results"))
    inspect_duplicates(str(base / "duplicates"), show_ids=args.show_duplicates)


if __name__ == "__main__":
    main()
