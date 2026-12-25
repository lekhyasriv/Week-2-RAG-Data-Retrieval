
import pytest

from src.retrieval.dense import DenseRetriever


class MockEmbedder:

    def embed(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class MockVectorStore:

    def search(self, query_embedding, top_k=5):
        return [
            {
                "text": "Machine learning is a branch of AI.",
                "metadata": {"chunk_id": 0},
                "score": 0.95
            }
        ][:top_k]


@pytest.fixture
def retriever():
    return DenseRetriever(
        embedder=MockEmbedder(),
        vector_store=MockVectorStore()
    )


def test_dense_retrieval_returns_results(retriever):
    results = retriever.retrieve("What is machine learning?")

    assert len(results) == 1
    assert results[0]["text"] == "Machine learning is a branch of AI."
    assert results[0]["score"] == 0.95
    assert results[0]["retrieval_method"] == "dense"


def test_dense_retrieval_respects_top_k(retriever):
    results = retriever.retrieve("machine learning", top_k=1)

    assert len(results) == 1


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_dense_rejects_invalid_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_dense_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("machine learning", top_k=top_k)


def test_dense_rejects_missing_embedder():
    with pytest.raises(ValueError):
        DenseRetriever(None, MockVectorStore())


def test_dense_rejects_missing_vector_store():
    with pytest.raises(ValueError):
        DenseRetriever(MockEmbedder(), None)
