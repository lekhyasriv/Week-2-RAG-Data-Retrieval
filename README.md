# Week-2-RAG-Data-Retrieval

A Retrieval-Augmented Generation (RAG) retrieval pipeline that extends the data ingestion workflow with multiple retrieval strategies, result fusion, reranking, and retrieval evaluation.

## Features

- Supports TXT, Markdown, and PDF document ingestion.
- Five chunking strategies: fixed-size, recursive, token-based, Markdown-aware, and semantic.
- Text preprocessing and cleaning.
- Sentence Transformer embeddings.
- FAISS-based dense vector retrieval.
- BM25-based sparse retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Maximal Marginal Relevance (MMR) for relevance and diversity.
- Optional cross-encoder reranking.
- Registry for managing retrieval strategies.
- Retrieval evaluation using standard ranking metrics.
- Benchmark script with JSON result export.
- Automated unit tests.

## Retrieval Methods

### 1. Dense Retrieval
Uses Sentence Transformer embeddings and FAISS similarity search to retrieve semantically similar document chunks.

### 2. Sparse Retrieval
Uses BM25 to rank documents based on keyword matching and term relevance.

### 3. Hybrid Retrieval
Combines dense and sparse retrieval results using Reciprocal Rank Fusion (RRF).

### 4. MMR Retrieval
Uses Maximal Marginal Relevance to balance query relevance and diversity among retrieved results.

### 5. Cross-Encoder Reranking
An optional second-stage reranking component that scores query-document pairs and reorders retrieved candidates based on relevance.

## Project Structure

```text
src/
├── document_loader/
├── preprocessing/
├── chunking/
├── embeddings/
├── vector_store/
├── retrieval/
│   ├── base.py
│   ├── dense.py
│   ├── sparse.py
│   ├── hybrid.py
│   ├── mmr.py
│   ├── reranker.py
│   └── registry.py
├── evaluation/
│   ├── metrics.py
│   └── runner.py
└── pipeline/
    ├── ingestion.py
    └── retrieval.py

data/
└── evaluation/
    ├── corpus/
    ├── queries.json
    └── benchmark_results.json

scripts/
└── evaluate_retrieval.py

tests/
requirements.txt
README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/lekhyasriv/Week-2-RAG-Data-Retrieval.git
cd Week-2-RAG-Data-Retrieval
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running Retrieval Evaluation

The evaluation script ingests the sample corpus, initializes the retrieval pipeline, executes queries using different retrieval methods, and displays benchmark results.

```bash
python -m scripts.evaluate_retrieval
```

The benchmark results are saved to:

```text
data/evaluation/benchmark_results.json
```

## Evaluation Metrics

The retrieval pipeline is evaluated using:

- **Precision@K:** Measures the proportion of retrieved results that are relevant.
- **Recall@K:** Measures the proportion of relevant documents successfully retrieved.
- **Hit Rate@K:** Measures whether at least one relevant document appears in the top K results.
- **Mean Reciprocal Rank (MRR):** Measures the ranking position of the first relevant result.
- **Normalized Discounted Cumulative Gain (NDCG):** Measures the quality of the ranking while considering the positions of relevant results.
- **Average Latency:** Measures the average retrieval time per query.

## Benchmark Results

The current evaluation uses 4 sample documents, producing 6 chunks, and 7 evaluation queries. Results are measured at K = 3.

| Metric | Dense | Sparse | Hybrid | MMR |
|---|---:|---:|---:|---:|
| Precision@3 | 0.4286 | 0.3810 | 0.4286 | 0.4286 |
| Recall@3 | 1.0000 | 0.9286 | 1.0000 | 1.0000 |
| Hit Rate@3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MRR | 1.0000 | 0.9286 | 1.0000 | 1.0000 |
| NDCG@3 | 1.0000 | 0.8920 | 0.9885 | 1.0000 |
| Latency (seconds) | 0.0094 | 0.0001 | 0.0074 | 0.0243 |

These results show that dense, hybrid, and MMR retrieval performed strongly on the current evaluation dataset. Sparse retrieval had the lowest latency but slightly lower ranking metrics.

**Note:** The evaluation corpus is small and intended for initial pipeline testing. These results should not be treated as a general performance comparison. Larger datasets and more queries are needed for a more reliable comparison.

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Current test status:

**245 tests passed.**

## Technologies

- Python
- Sentence Transformers
- FAISS
- BM25 (`rank-bm25`)
- NumPy
- PyTorch
- Tiktoken
- Markdown-it-py
- PyPDF
- Pytest

## Future Scope

- Evaluate retrieval methods on larger datasets.
- Experiment with additional embedding models.
- Optimize retrieval latency for larger collections.
- Explore improvements to hybrid ranking and reranking.
- Expand evaluation queries and relevance annotations.
