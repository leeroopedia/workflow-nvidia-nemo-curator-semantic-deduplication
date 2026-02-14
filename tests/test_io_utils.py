"""Tests for I/O utility functions."""

import os
import tempfile

import pandas as pd
import pytest


def test_discover_parquet_files():
    """Test file discovery finds Parquet files recursively."""
    from src.utils.io_utils import discover_parquet_files

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test files
        os.makedirs(os.path.join(tmpdir, "sub"))
        pd.DataFrame({"id": [1]}).to_parquet(os.path.join(tmpdir, "a.parquet"))
        pd.DataFrame({"id": [2]}).to_parquet(os.path.join(tmpdir, "sub", "b.parquet"))

        # Also create a non-parquet file that should be ignored
        with open(os.path.join(tmpdir, "readme.txt"), "w") as f:
            f.write("test")

        files = discover_parquet_files(tmpdir)
        assert len(files) == 2
        assert all(f.endswith(".parquet") for f in files)


def test_discover_parquet_files_empty_dir():
    """Test file discovery on an empty directory."""
    from src.utils.io_utils import discover_parquet_files

    with tempfile.TemporaryDirectory() as tmpdir:
        files = discover_parquet_files(tmpdir)
        assert files == []


def test_discover_centroid_partitions():
    """Test centroid partition discovery."""
    from src.utils.io_utils import discover_centroid_partitions

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(3):
            centroid_dir = os.path.join(tmpdir, f"centroid={i}")
            os.makedirs(centroid_dir)
            pd.DataFrame({"id": [f"doc_{i}"]}).to_parquet(
                os.path.join(centroid_dir, "data.parquet")
            )

        partitions = discover_centroid_partitions(tmpdir)
        assert len(partitions) == 3
        assert 0 in partitions
        assert 1 in partitions
        assert 2 in partitions


def test_estimate_parquet_rows():
    """Test row count estimation."""
    from src.utils.io_utils import estimate_parquet_rows

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test.parquet")
        pd.DataFrame({"id": range(100)}).to_parquet(filepath)

        rows = estimate_parquet_rows(filepath)
        assert rows == 100
