"""Tests for the duplicate identifier module."""

import os
import tempfile

import pandas as pd
import pytest


def test_duplicate_identifier_finds_duplicates():
    """Test that duplicates above threshold are identified."""
    from src.dedup.identify_duplicates import DuplicateIdentifier

    with tempfile.TemporaryDirectory() as tmpdir:
        pairwise_dir = os.path.join(tmpdir, "pairwise")
        output_dir = os.path.join(tmpdir, "duplicates")
        os.makedirs(pairwise_dir)

        # Create pairwise results with known similarity scores
        df = pd.DataFrame({
            "id": ["doc_001", "doc_002", "doc_003", "doc_004"],
            "max_id": ["doc_000", "doc_000", "doc_000", "doc_000"],
            "cosine_sim_score": [0.99, 0.80, 0.97, 0.50],
        })
        df.to_parquet(os.path.join(pairwise_dir, "cluster_0.parquet"), index=False)

        identifier = DuplicateIdentifier(eps=0.05)  # threshold = 0.95
        results = identifier.run(pairwise_dir, output_dir)

        assert results["num_duplicates"] == 2  # doc_001 (0.99) and doc_003 (0.97)
        assert os.path.exists(results["output_file"])


def test_duplicate_identifier_no_duplicates():
    """Test behavior when no duplicates are found."""
    from src.dedup.identify_duplicates import DuplicateIdentifier

    with tempfile.TemporaryDirectory() as tmpdir:
        pairwise_dir = os.path.join(tmpdir, "pairwise")
        output_dir = os.path.join(tmpdir, "duplicates")
        os.makedirs(pairwise_dir)

        df = pd.DataFrame({
            "id": ["doc_001"],
            "max_id": ["doc_000"],
            "cosine_sim_score": [0.50],
        })
        df.to_parquet(os.path.join(pairwise_dir, "cluster_0.parquet"), index=False)

        identifier = DuplicateIdentifier(eps=0.05)
        results = identifier.run(pairwise_dir, output_dir)

        assert results["num_duplicates"] == 0


def test_duplicate_identifier_invalid_eps():
    """Test that invalid eps values are rejected."""
    from src.dedup.identify_duplicates import DuplicateIdentifier

    with pytest.raises(ValueError, match="eps must be in"):
        DuplicateIdentifier(eps=0.0)

    with pytest.raises(ValueError, match="eps must be in"):
        DuplicateIdentifier(eps=1.0)

    with pytest.raises(ValueError, match="eps must be in"):
        DuplicateIdentifier(eps=-0.1)
