
import pytest

from src.retrieval.hybrid import HybridRetriever


class MockDenseRetriever:
    def retrieve(self, query, top_k=5):
        return [
            {
                "text": "Machine learning uses algorithms.",
                "metadata": {"chunk_id": 0},
                "score": 0.95,
                "retrieval_method": "dense"
            },
            {
                "text": "Neural networks power deep learning.",
                "metadata": {"chunk_id": 1},
                "score": 0.85,
                "retrieval_method": "dense"
            }
        ][:top_k]


class MockSparseRetriever:
    def retrieve(self, query, top_k=5):
        return [
            {
                "text": "Neural networks power deep learning.",
                "metadata": {"chunk_id": 1},
                "score": 2.5,
                "retrieval_method": "sparse"
            },
            {
                "text": "Python is a programming language.",
                "metadata": {"chunk_id": 2},
                "score": 1.8,
                "retrieval_method": "sparse"
            }
        ][:top_k]


@pytest.fixture
def retriever():
    return HybridRetriever(
        MockDenseRetriever(),
        MockSparseRetriever()
    )


def test_hybrid_returns_results(retriever):
    results = retriever.retrieve("machine learning")

    assert len(results) == 3
    assert all(item["retrieval_method"] == "hybrid" for item in results)


def test_hybrid_merges_duplicate_documents(retriever):
    results = retriever.retrieve("machine learning")

    matching = [
        item for item in results
        if item["metadata"]["chunk_id"] == 1
    ]

    assert len(matching) == 1


def test_hybrid_ranks_shared_document_first(retriever):
    results = retriever.retrieve("machine learning")

    assert results[0]["metadata"]["chunk_id"] == 1


def test_hybrid_respects_top_k(retriever):
    results = retriever.retrieve("machine learning", top_k=2)

    assert len(results) == 2


def test_hybrid_calculates_rrf_score(retriever):
    results = retriever.retrieve("machine learning")

    shared_document = next(
        item for item in results
        if item["metadata"]["chunk_id"] == 1
    )

    expected_score = (1 / 62) + (1 / 61)

    assert shared_document["score"] == pytest.approx(expected_score)


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_hybrid_rejects_invalid_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_hybrid_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("machine learning", top_k=top_k)


def test_hybrid_rejects_missing_dense_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(None, MockSparseRetriever())


def test_hybrid_rejects_missing_sparse_retriever():
    with pytest.raises(ValueError):
        HybridRetriever(MockDenseRetriever(), None)


@pytest.mark.parametrize("rrf_k", [0, -1, 1.5, True, "60", None])
def test_hybrid_rejects_invalid_rrf_k(rrf_k):
    with pytest.raises(ValueError):
        HybridRetriever(
            MockDenseRetriever(),
            MockSparseRetriever(),
            rrf_k=rrf_k
        )
