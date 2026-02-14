#!/usr/bin/env python3
"""
Generate sample embedding data for testing the semantic deduplication pipeline.

Creates Parquet files with synthetic embeddings, including deliberate
near-duplicates to verify the pipeline identifies them correctly.

Usage:
    python scripts/generate_sample_data.py --output-dir ./data/embeddings --num-docs 10000
    python scripts/generate_sample_data.py --help
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


def generate_sample_embeddings(
    num_docs: int = 10000,
    embedding_dim: int = 768,
    num_duplicates: int = 500,
    duplicate_noise: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a DataFrame of synthetic embeddings with known duplicates.

    Args:
        num_docs: Total number of documents to generate.
        embedding_dim: Dimensionality of embedding vectors.
        num_duplicates: Number of near-duplicate pairs to inject.
        duplicate_noise: Amount of noise to add to duplicates (smaller = more similar).
        seed: Random seed for reproducibility.

    Returns:
        pandas DataFrame with 'id' and 'embeddings' columns.
    """
    rng = np.random.RandomState(seed)

    # Generate base embeddings
    num_originals = num_docs - num_duplicates
    embeddings = rng.randn(num_originals, embedding_dim).astype(np.float32)

    # Normalize to unit vectors
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    # Create near-duplicates by adding small noise to random originals
    source_indices = rng.choice(num_originals, size=num_duplicates, replace=True)
    noise = rng.randn(num_duplicates, embedding_dim).astype(np.float32) * duplicate_noise
    duplicate_embeddings = embeddings[source_indices] + noise
    # Re-normalize
    dup_norms = np.linalg.norm(duplicate_embeddings, axis=1, keepdims=True)
    duplicate_embeddings = duplicate_embeddings / np.maximum(dup_norms, 1e-12)

    # Combine
    all_embeddings = np.vstack([embeddings, duplicate_embeddings])

    # Create IDs
    ids = [f"doc_{i:06d}" for i in range(len(all_embeddings))]

    # Shuffle
    shuffle_idx = rng.permutation(len(all_embeddings))
    all_embeddings = all_embeddings[shuffle_idx]
    ids = [ids[i] for i in shuffle_idx]

    # Convert embeddings to lists for Parquet storage
    df = pd.DataFrame({
        "id": ids,
        "embeddings": [emb.tolist() for emb in all_embeddings],
    })

    logger.info(
        f"Generated {len(df)} documents ({num_originals} originals + "
        f"{num_duplicates} near-duplicates) with dim={embedding_dim}"
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=str, default="./data/embeddings",
        help="Output directory for Parquet files",
    )
    parser.add_argument(
        "--num-docs", type=int, default=10000,
        help="Total number of documents to generate",
    )
    parser.add_argument(
        "--embedding-dim", type=int, default=768,
        help="Embedding vector dimensionality",
    )
    parser.add_argument(
        "--num-duplicates", type=int, default=500,
        help="Number of near-duplicate pairs to inject",
    )
    parser.add_argument(
        "--duplicate-noise", type=float, default=0.01,
        help="Noise level for near-duplicates (smaller = more similar)",
    )
    parser.add_argument(
        "--num-files", type=int, default=4,
        help="Number of Parquet files to split data across",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = generate_sample_embeddings(
        num_docs=args.num_docs,
        embedding_dim=args.embedding_dim,
        num_duplicates=args.num_duplicates,
        duplicate_noise=args.duplicate_noise,
        seed=args.seed,
    )

    # Split into multiple files
    chunk_size = len(df) // args.num_files
    for i in range(args.num_files):
        start = i * chunk_size
        end = start + chunk_size if i < args.num_files - 1 else len(df)
        chunk = df.iloc[start:end]

        filepath = os.path.join(args.output_dir, f"embeddings_{i:04d}.parquet")
        chunk.to_parquet(filepath, index=False, engine="pyarrow")
        logger.info(f"Wrote {len(chunk)} documents to {filepath}")

    logger.success(
        f"Generated {len(df)} documents across {args.num_files} files "
        f"in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
