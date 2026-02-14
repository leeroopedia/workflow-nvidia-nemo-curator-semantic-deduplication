"""
Utility functions for embedding manipulation and normalization.

Provides helpers for converting DataFrame embedding columns into arrays
and normalizing embedding vectors for cosine similarity computation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

if TYPE_CHECKING:
    import cudf
    import cupy as cp


def get_array_from_df(df: "cudf.DataFrame", embedding_col: str) -> "cp.ndarray":
    """Convert a DataFrame column of list-type embeddings to a 2D cupy array.

    Args:
        df: cuDF DataFrame containing the embedding column.
        embedding_col: Name of the column containing list-type embeddings.

    Returns:
        2D cupy array of shape (num_rows, embedding_dim).
    """
    return df[embedding_col].list.leaves.values.reshape(len(df), -1)


def normalize_embeddings(embeddings: "cp.ndarray") -> "cp.ndarray":
    """L2-normalize embedding vectors so cosine similarity becomes a dot product.

    Args:
        embeddings: 2D cupy array of shape (N, D).

    Returns:
        L2-normalized cupy array of the same shape.
    """
    import cupy as cp

    norms = cp.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = cp.maximum(norms, 1e-12)  # avoid division by zero
    return embeddings / norms


def normalize_embeddings_in_df(
    df: "cudf.DataFrame", embedding_col: str
) -> "cudf.DataFrame":
    """Normalize embeddings stored in a DataFrame column in-place.

    Reads the embedding column, converts to a torch tensor for normalization,
    then writes the normalized values back into the DataFrame.

    Args:
        df: cuDF DataFrame containing the embedding column.
        embedding_col: Name of the embedding column.

    Returns:
        The DataFrame with normalized embedding values.
    """
    import cupy as cp

    embeddings = get_array_from_df(df, embedding_col)
    tensor = torch.as_tensor(embeddings, device="cuda")
    normalized = tensor / torch.norm(tensor, dim=1, keepdim=True).clamp(min=1e-12)
    normalized_cp = cp.asarray(normalized)

    # Rebuild the list column from the normalized flat array
    from cudf.core.column import as_column

    flat = normalized_cp.ravel()
    dim = normalized_cp.shape[1]
    offsets = cp.arange(0, len(df) * dim + 1, dim, dtype=cp.int32)

    import cudf

    df[embedding_col] = cudf.Series(
        cudf.core.column.build_list_column(
            indices=as_column(offsets),
            elements=as_column(flat),
            size=len(df),
        )
    )
    return df
