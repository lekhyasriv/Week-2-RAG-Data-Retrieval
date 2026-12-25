
import numpy as np
import pytest

from src.retrieval.mmr import MMRRetriever


class MockEmbedder:
    def embed(self, texts):
        embeddings = {
            "machine learning": [1.0, 0.0, 0.0],
            "Machine learning algorithms": [0.95, 0.312, 0.0],
            "Machine learning techniques": [0.94, 0.34, 0.0],
            "Neural network architecture": [0.85, -0.527, 0.0],
            "Python programming language": [0.0, 0.0, 1.0],
        }
        return [embeddings[text] for text in texts]


class MockIndex:
    ntotal = 4


class MockVectorStore:
    index = MockIndex()

    def search(self, query_embedding, top_k=5):
        documents = [
            {
                "text": "Machine learning algorithms",
                "metadata": {"chunk_id": 0},
                "score": 0.99
            },
            {
                "text": "Machine learning techniques",
                "metadata": {"chunk_id": 1},
                "score": 0.98
            },
            {
                "text": "Neural network architecture",
                "metadata": {"chunk_id": 2},
                "score": 0.80
            },
            {
                "text": "Python programming language",
                "metadata": {"chunk_id": 3},
                "score": 0.70
            }
        ]
        return documents[:top_k]


@pytest.fixture
def retriever():
    return MMRRetriever(
        MockEmbedder(),
        MockVectorStore(),
        lambda_mult=0.5,
        fetch_k=4
    )


def test_mmr_returns_results(retriever):
    results = retriever.retrieve("machine learning", top_k=2)

    assert len(results) == 2
    assert all(item["retrieval_method"] == "mmr" for item in results)


def test_mmr_returns_unique_documents(retriever):
    results = retriever.retrieve("machine learning", top_k=3)

    chunk_ids = [item["metadata"]["chunk_id"] for item in results]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_mmr_respects_top_k(retriever):
    results = retriever.retrieve("machine learning", top_k=1)

    assert len(results) == 1


def test_mmr_prioritizes_relevance_when_lambda_is_one():
    retriever = MMRRetriever(
        MockEmbedder(),
        MockVectorStore(),
        lambda_mult=1.0,
        fetch_k=4
    )

    results = retriever.retrieve("machine learning", top_k=2)

    assert results[0]["metadata"]["chunk_id"] == 0
    assert results[1]["metadata"]["chunk_id"] == 1


def test_mmr_balances_relevance_and_diversity(retriever):
    results = retriever.retrieve("machine learning", top_k=2)

    chunk_ids = [item["metadata"]["chunk_id"] for item in results]

    assert chunk_ids == [0, 2]


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_mmr_rejects_invalid_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_mmr_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("machine learning", top_k=top_k)


@pytest.mark.parametrize("lambda_mult", [-0.1, 1.1, "0.5", None, True])
def test_mmr_rejects_invalid_lambda(lambda_mult):
    with pytest.raises(ValueError):
        MMRRetriever(
            MockEmbedder(),
            MockVectorStore(),
            lambda_mult=lambda_mult
        )


@pytest.mark.parametrize("fetch_k", [0, -1, 1.5, True, "20", None])
def test_mmr_rejects_invalid_fetch_k(fetch_k):
    with pytest.raises(ValueError):
        MMRRetriever(
            MockEmbedder(),
            MockVectorStore(),
            fetch_k=fetch_k
        )


def test_mmr_rejects_missing_embedder():
    with pytest.raises(ValueError):
        MMRRetriever(None, MockVectorStore())


def test_mmr_rejects_missing_vector_store():
    with pytest.raises(ValueError):
        MMRRetriever(MockEmbedder(), None)


def test_mmr_returns_empty_for_empty_index():
    class EmptyVectorStore:
        index = MockIndex()
        index.ntotal = 0

        def search(self, query_embedding, top_k=5):
            return []

    retriever = MMRRetriever(
        MockEmbedder(),
        EmptyVectorStore()
    )

    assert retriever.retrieve("machine learning") == []
