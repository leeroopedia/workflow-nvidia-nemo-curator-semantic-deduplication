"""Tests for the ranking strategy module."""

import pytest


def test_ranking_strategy_creation():
    """Test that ranking strategies can be created with valid parameters."""
    from src.similarity.ranking import RankingStrategy

    # Sort-based strategy
    strategy = RankingStrategy.metadata_based(
        metadata_cols=["cosine_dist_to_cent"],
        ascending=False,
    )
    assert strategy.strategy == "sort"
    assert strategy.metadata_cols == ["cosine_dist_to_cent"]
    assert strategy.ascending == [False]

    # Random strategy
    strategy = RankingStrategy.random(random_seed=123)
    assert strategy.strategy == "random"
    assert strategy.random_seed == 123


def test_ranking_ascending_validation():
    """Test that ascending list length must match metadata_cols."""
    from src.similarity.ranking import RankingStrategy

    with pytest.raises(ValueError, match="Length of ascending"):
        RankingStrategy(
            metadata_cols=["col1", "col2"],
            ascending=[True],  # Length mismatch
        )


def test_ranking_invalid_strategy():
    """Test that invalid strategy raises ValueError."""
    from src.similarity.ranking import RankingStrategy

    strategy = RankingStrategy(metadata_cols=[], strategy="invalid")  # type: ignore
    with pytest.raises(ValueError, match="Unknown strategy"):
        import pandas as pd
        # Use pandas DataFrame as a stand-in (cudf may not be available)
        strategy.rank_cluster(pd.DataFrame({"a": [1, 2, 3]}))
