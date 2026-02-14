# NVIDIA NeMo Curator - Semantic Deduplication

> Remove semantically duplicate documents from large-scale datasets using GPU-accelerated embedding clustering and pairwise similarity.

## Overview

### What is this?

Semantic deduplication identifies and removes documents that express the same meaning, even when written with different words. Unlike exact or fuzzy deduplication (which detect textual overlap), this workflow operates on embedding vectors to catch paraphrases, reworded passages, and semantically redundant content.

### Why use this?

Large training datasets for LLMs and multimodal models often contain semantically redundant documents that inflate dataset size without adding information diversity. This redundancy wastes compute during training and can bias the model. Semantic deduplication catches duplicates that surface-level methods miss, producing cleaner, more diverse training data.

### When to use this?

Use this workflow when you have pre-computed embedding vectors (e.g., from a sentence transformer, CLIP, or vLLM embedding model) and want to identify semantically redundant content. It is typically applied **after** exact and fuzzy deduplication to catch the remaining semantic overlap.

**Example use cases:**
- Deduplicating web-crawled text corpora before LLM training
- Removing semantically similar video/image descriptions from multimodal datasets
- Cleaning research paper abstracts or news articles with overlapping content
- Post-processing embeddings from any domain where near-duplicate meaning needs to be detected

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x
- RAPIDS libraries (cuML, cuDF, cuPy) - install via conda from the `rapidsai` channel
- PyTorch 2.0+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-curator-semantic-deduplication.git
cd workflow-nvidia-nemo-curator-semantic-deduplication
pip install -r requirements.txt
```

For GPU libraries, use conda:

```bash
conda install -c rapidsai -c conda-forge -c nvidia cuml cudf cupy cuda-version=12.6
```

### Basic Usage

```bash
# 1. Generate sample data (for testing)
python scripts/generate_sample_data.py --output-dir ./data/embeddings --num-docs 10000

# 2. Run the pipeline
python scripts/run_pipeline.py \
    --input-path ./data/embeddings \
    --output-path ./output \
    --n-clusters 50 \
    --eps 0.05

# 3. Inspect results
python scripts/inspect_results.py --output-path ./output --show-duplicates
```

Or use a YAML config file:

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

---

## Project Structure

```
workflow-nvidia-nemo-curator-semantic-deduplication/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py               # End-to-end pipeline orchestrator
│   ├── clustering/
│   │   ├── __init__.py
│   │   └── kmeans.py             # GPU-accelerated KMeans clustering
│   ├── similarity/
│   │   ├── __init__.py
│   │   ├── pairwise.py           # Pairwise cosine similarity computation
│   │   └── ranking.py            # Document ranking strategies
│   ├── dedup/
│   │   ├── __init__.py
│   │   └── identify_duplicates.py  # Epsilon-based duplicate identification
│   └── utils/
│       ├── __init__.py
│       ├── embedding_utils.py    # Embedding array manipulation
│       └── io_utils.py           # File discovery and Parquet I/O
├── scripts/
│   ├── run_pipeline.py           # Main entry point
│   ├── generate_sample_data.py   # Create test data with known duplicates
│   └── inspect_results.py        # Analyze pipeline output
└── tests/
    ├── __init__.py
    ├── test_ranking.py
    ├── test_io_utils.py
    └── test_duplicate_identifier.py
```

**Why this structure?** This is a data processing pipeline with three distinct stages (clustering, similarity, dedup). Each stage has its own module under `src/`, with shared utilities separated out. The `config/` directory externalizes all tunable parameters, and `scripts/` provides clear entry points for running, data generation, and result inspection.

---

## Configuration

All parameters can be set via the YAML config file (`config/default.yaml`) or overridden on the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_clusters` | Number of KMeans clusters. Use >= 1000 for large datasets to avoid OOM | `1000` |
| `eps` | Epsilon threshold: documents with similarity >= (1 - eps) are duplicates. Smaller = stricter | `0.05` |
| `which_to_keep` | Which document to keep in a duplicate pair: `"hard"` (outlier), `"easy"` (centroid-proximate), `"random"` | `"hard"` |
| `distance_metric` | Distance metric for ranking: `"cosine"` or `"l2"` | `"cosine"` |
| `pairwise_batch_size` | Batch size for pairwise similarity matrix computation. Larger = faster but more GPU memory | `1024` |
| `id_field` | Column name for document IDs in input Parquet files | `"id"` |
| `embedding_field` | Column name for embedding vectors in input Parquet files | `"embeddings"` |
| `max_iter` | Maximum KMeans iterations | `300` |

### Input Data Format

Input Parquet files must contain at minimum:
- An **ID column** (string or integer) uniquely identifying each document
- An **embedding column** containing list-type float vectors (e.g., 768-dimensional)

Example schema:
```
id: string
embeddings: list<float32>
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: KMeans Clustering

Groups document embeddings into `n_clusters` clusters using GPU-accelerated RAPIDS cuML KMeans. Each cluster contains documents whose embeddings are geometrically close. Output is partitioned by centroid:

```
output/kmeans_results/
├── centroid=0/
│   └── data.parquet
├── centroid=1/
│   └── data.parquet
└── ...
```

#### Step 2: Pairwise Similarity

For each cluster, computes all-pairs cosine similarity between documents. Uses a batched approach (O(N*B) memory instead of O(N^2)) to handle large clusters. Documents are ranked according to `which_to_keep` before comparison.

Output: one Parquet file per cluster with columns `[id, max_id, cosine_sim_score]`.

#### Step 3: Duplicate Identification (Optional)

Filters document pairs where `cosine_sim_score >= (1 - eps)` and outputs the IDs of documents to remove. Only runs if `eps` is provided.

Output: `output/duplicates/duplicate_ids.parquet` with a single `id` column.

### Advanced Options

```bash
# Score-only mode (no duplicate identification)
python scripts/run_pipeline.py \
    --input-path ./data/embeddings \
    --output-path ./output \
    --n-clusters 1000
    # Omit --eps to skip duplicate identification

# Use L2 distance and keep centroid-proximate documents
python scripts/run_pipeline.py \
    --config config/default.yaml \
    --distance-metric l2 \
    --which-to-keep easy

# Use a separate cache directory for intermediate files
python scripts/run_pipeline.py \
    --config config/default.yaml \
    --cache-path /fast-storage/cache
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Note: Tests for the ranking strategy and I/O utilities run without GPU. The full pipeline tests require an NVIDIA GPU with RAPIDS installed.

### Code Style

The project follows standard Python conventions with type hints on all function signatures and module/function docstrings.

---

## References

- [NVIDIA NeMo Curator Repository](https://github.com/NVIDIA/NeMo-Curator)
- [NeMo Curator Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/datacuration/index.html)
- [RAPIDS cuML KMeans](https://docs.rapids.ai/api/cuml/stable/api/#k-means-clustering)
- [SemDeDup: Data-efficient learning at web-scale through semantic deduplication](https://arxiv.org/abs/2303.09540) - Abbas et al., 2023

---

## License

This project is provided under the Apache License 2.0, consistent with the NVIDIA NeMo Curator project it is derived from.
