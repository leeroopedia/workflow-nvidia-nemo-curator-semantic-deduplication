"""
I/O utility functions for reading, writing, and discovering Parquet files.

Handles file discovery across local and remote filesystems, reading
embedding data, and writing partitioned output.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from loguru import logger


def discover_parquet_files(
    input_path: str | list[str],
    extensions: list[str] | None = None,
) -> list[str]:
    """Discover all Parquet files under the given path(s).

    Args:
        input_path: Directory path or list of directory paths to search.
        extensions: File extensions to include. Defaults to [".parquet"].

    Returns:
        Sorted list of absolute file paths.
    """
    if extensions is None:
        extensions = [".parquet"]

    paths = [input_path] if isinstance(input_path, str) else input_path
    files: list[str] = []

    for path in paths:
        p = Path(path)
        if p.is_file() and p.suffix in extensions:
            files.append(str(p.resolve()))
        elif p.is_dir():
            for ext in extensions:
                files.extend(str(f.resolve()) for f in p.rglob(f"*{ext}"))
        else:
            logger.warning(f"Path does not exist or is not a file/directory: {path}")

    files.sort()
    logger.info(f"Discovered {len(files)} files across {len(paths)} input path(s)")
    return files


def read_parquet_files(
    files: list[str],
    columns: list[str] | None = None,
) -> "pq.ParquetDataset":
    """Create a PyArrow ParquetDataset from a list of files.

    Args:
        files: List of Parquet file paths.
        columns: Optional list of columns to read.

    Returns:
        PyArrow ParquetDataset object.
    """
    import pyarrow.dataset as ds

    dataset = ds.dataset(files, format="parquet")
    if columns:
        dataset = dataset.scanner(columns=columns).to_reader()
    return dataset


def write_parquet_partitioned(
    df: Any,
    output_path: str,
    partition_cols: list[str] | None = None,
    filename: str | None = None,
) -> str:
    """Write a DataFrame to Parquet, optionally partitioned by columns.

    Args:
        df: pandas or cuDF DataFrame to write.
        output_path: Base output directory.
        partition_cols: Columns to partition by (creates subdirectories).
        filename: Specific filename for the output file.

    Returns:
        Path to the written output.
    """
    os.makedirs(output_path, exist_ok=True)

    if partition_cols:
        # Use pandas for partitioned writes
        import pandas as pd

        if not isinstance(df, pd.DataFrame):
            df = df.to_pandas()
        df.to_parquet(
            output_path,
            partition_cols=partition_cols,
            index=False,
            engine="pyarrow",
        )
        return output_path
    else:
        filepath = os.path.join(output_path, filename or "output.parquet")
        import pandas as pd

        if not isinstance(df, pd.DataFrame):
            df = df.to_pandas()
        df.to_parquet(filepath, index=False, engine="pyarrow")
        return filepath


def discover_centroid_partitions(kmeans_output_path: str) -> dict[int, list[str]]:
    """Discover centroid-partitioned directories from KMeans output.

    Expects a directory structure like:
        kmeans_output_path/centroid=0/*.parquet
        kmeans_output_path/centroid=1/*.parquet
        ...

    Args:
        kmeans_output_path: Path to the KMeans output directory.

    Returns:
        Dictionary mapping centroid IDs to lists of Parquet file paths.
    """
    centroid_dirs: dict[int, list[str]] = {}
    base = Path(kmeans_output_path)

    if not base.exists():
        logger.warning(f"KMeans output path does not exist: {kmeans_output_path}")
        return centroid_dirs

    for entry in sorted(base.iterdir()):
        if entry.is_dir() and entry.name.startswith("centroid="):
            try:
                centroid_id = int(entry.name.split("=")[1])
            except (ValueError, IndexError):
                continue
            files = sorted(str(f) for f in entry.rglob("*.parquet"))
            if files:
                centroid_dirs[centroid_id] = files

    logger.info(
        f"Found {len(centroid_dirs)} centroid partitions in {kmeans_output_path}"
    )
    return centroid_dirs


def estimate_parquet_rows(filepath: str) -> int:
    """Estimate the number of rows in a Parquet file without reading data.

    Args:
        filepath: Path to a Parquet file.

    Returns:
        Number of rows in the file.
    """
    metadata = pq.read_metadata(filepath)
    return metadata.num_rows
