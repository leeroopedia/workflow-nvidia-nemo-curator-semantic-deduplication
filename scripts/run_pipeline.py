#!/usr/bin/env python3
"""
Run the semantic deduplication pipeline.

Executes the full three-stage workflow: KMeans clustering, pairwise
similarity computation, and optional duplicate identification.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --input-path ./data/embeddings --output-path ./output --n-clusters 1000 --eps 0.05
    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PipelineConfig, SemanticDeduplicationPipeline


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_config(args: argparse.Namespace) -> PipelineConfig:
    """Build PipelineConfig from CLI arguments, optionally overlaying a YAML config."""
    config_dict: dict = {}

    # Load base config from YAML if provided
    if args.config:
        config_dict = load_config(args.config)
        logger.info(f"Loaded config from {args.config}")

    # CLI arguments override YAML values
    cli_overrides = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "n_clusters": args.n_clusters,
        "id_field": args.id_field,
        "embedding_field": args.embedding_field,
        "eps": args.eps,
        "which_to_keep": args.which_to_keep,
        "distance_metric": args.distance_metric,
        "pairwise_batch_size": args.pairwise_batch_size,
        "max_iter": args.max_iter,
        "cache_path": args.cache_path,
        "verbose": args.verbose,
    }

    for key, value in cli_overrides.items():
        if value is not None:
            config_dict[key] = value

    return PipelineConfig(**config_dict)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML configuration file (CLI args override file values)",
    )

    # Required paths
    parser.add_argument(
        "--input-path", type=str, default=None,
        help="Path to directory containing embedding Parquet files",
    )
    parser.add_argument(
        "--output-path", type=str, default=None,
        help="Base output directory for results",
    )

    # Core parameters
    parser.add_argument(
        "--n-clusters", type=int, default=None,
        help="Number of KMeans clusters (default: 1000)",
    )
    parser.add_argument(
        "--eps", type=float, default=None,
        help="Epsilon threshold for duplicate identification (default: None = scores only)",
    )

    # Data schema
    parser.add_argument(
        "--id-field", type=str, default=None,
        help="Column name for document IDs (default: 'id')",
    )
    parser.add_argument(
        "--embedding-field", type=str, default=None,
        help="Column name for embedding vectors (default: 'embeddings')",
    )

    # Ranking
    parser.add_argument(
        "--which-to-keep", type=str, choices=["hard", "easy", "random"],
        default=None,
        help="Ranking strategy: 'hard' (outliers), 'easy' (centroid), 'random'",
    )
    parser.add_argument(
        "--distance-metric", type=str, choices=["cosine", "l2"],
        default=None,
        help="Distance metric for ranking (default: 'cosine')",
    )

    # Performance
    parser.add_argument(
        "--pairwise-batch-size", type=int, default=None,
        help="Batch size for pairwise similarity computation (default: 1024)",
    )
    parser.add_argument(
        "--max-iter", type=int, default=None,
        help="Maximum KMeans iterations (default: 300)",
    )

    # Optional
    parser.add_argument(
        "--cache-path", type=str, default=None,
        help="Directory for intermediate results (default: same as output-path)",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=None,
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Validate that we have required paths
    config = build_config(args)
    if not config.input_path:
        parser.error("--input-path is required (or set input_path in config YAML)")
    if not config.output_path:
        parser.error("--output-path is required (or set output_path in config YAML)")

    # Run pipeline
    pipeline = SemanticDeduplicationPipeline(config)
    results = pipeline.run()

    # Write results summary
    summary_path = Path(config.output_path) / "pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results summary written to {summary_path}")


if __name__ == "__main__":
    main()
