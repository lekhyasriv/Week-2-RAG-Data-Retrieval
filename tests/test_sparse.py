
import pytest

from src.retrieval.sparse import SparseRetriever


@pytest.fixture
def retriever():
    documents = [
        {
            "text": "Machine learning is a branch of artificial intelligence.",
            "metadata": {"chunk_id": 0}
        },
        {
            "text": "Deep learning uses neural networks for complex tasks.",
            "metadata": {"chunk_id": 1}
        },
        {
            "text": "Python is a popular programming language.",
            "metadata": {"chunk_id": 2}
        },
        {
            "text": "Artificial intelligence enables machines to perform intelligent tasks.",
            "metadata": {"chunk_id": 3}
        }
    ]

    return SparseRetriever(documents)


def test_sparse_retrieval_returns_results(retriever):
    results = retriever.retrieve("machine learning")

    assert len(results) == 4
    assert results[0]["text"]
    assert results[0]["retrieval_method"] == "sparse"
    assert isinstance(results[0]["score"], float)


def test_sparse_retrieval_respects_top_k(retriever):
    results = retriever.retrieve("machine learning", top_k=2)

    assert len(results) == 2


def test_sparse_retrieval_ranks_relevant_documents(retriever):
    results = retriever.retrieve("machine learning")

    assert "Machine learning" in results[0]["text"]


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_sparse_rejects_invalid_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_sparse_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("machine learning", top_k=top_k)


def test_sparse_rejects_empty_documents():
    with pytest.raises(ValueError):
        SparseRetriever([])


def test_sparse_rejects_invalid_document_type():
    with pytest.raises(TypeError):
        SparseRetriever(["invalid document"])


def test_sparse_rejects_missing_document_text():
    with pytest.raises(ValueError):
        SparseRetriever([{"metadata": {"chunk_id": 0}}])


def test_sparse_rejects_empty_document_text():
    with pytest.raises(ValueError):
        SparseRetriever([{"text": "   "}])
