"""Utility functions for the semantic deduplication pipeline."""

from src.utils.embedding_utils import get_array_from_df, normalize_embeddings
from src.utils.io_utils import (
    discover_parquet_files,
    read_parquet_files,
    write_parquet_partitioned,
)

__all__ = [
    "get_array_from_df",
    "normalize_embeddings",
    "discover_parquet_files",
    "read_parquet_files",
    "write_parquet_partitioned",
]
