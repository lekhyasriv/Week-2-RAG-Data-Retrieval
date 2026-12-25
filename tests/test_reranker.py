
import numpy as np
import pytest

import src.retrieval.reranker as reranker_module
from src.retrieval.reranker import CrossEncoderReranker


class MockCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None
        self.received_batch_size = None

    def predict(self, pairs, batch_size, show_progress_bar):
        self.received_pairs = pairs
        self.received_batch_size = batch_size
        return np.array(self.scores)


@pytest.fixture
def documents():
    return [
        {"text": "Python is a programming language.", "metadata": {"chunk_id": "1"}},
        {"text": "Machine learning uses algorithms.", "metadata": {"chunk_id": "2"}},
        {"text": "Python supports machine learning.", "metadata": {"chunk_id": "3"}},
    ]


def test_reranker_sorts_documents_by_score(documents):
    model = MockCrossEncoder([0.3, 0.9, 0.6])
    reranker = CrossEncoderReranker(model=model)

    results = reranker.rerank("machine learning", documents)

    assert [item["metadata"]["chunk_id"]
            for item in results] == ["2", "3", "1"]
    assert [item["score"] for item in results] == [0.9, 0.6, 0.3]


def test_reranker_returns_top_k(documents):
    model = MockCrossEncoder([0.3, 0.9, 0.6])
    reranker = CrossEncoderReranker(model=model)

    results = reranker.rerank("machine learning", documents, top_k=2)

    assert len(results) == 2
    assert results[0]["metadata"]["chunk_id"] == "2"


def test_reranker_preserves_document_metadata(documents):
    model = MockCrossEncoder([0.3, 0.9, 0.6])
    reranker = CrossEncoderReranker(model=model)

    results = reranker.rerank("machine learning", documents)

    assert results[0]["metadata"] == {"chunk_id": "2"}
    assert results[0]["retrieval_method"] == "cross_encoder"


def test_reranker_passes_query_document_pairs(documents):
    model = MockCrossEncoder([0.3, 0.9, 0.6])
    reranker = CrossEncoderReranker(model=model)

    reranker.rerank("machine learning", documents)

    assert model.received_pairs == [
        ("machine learning", document["text"])
        for document in documents
    ]


def test_reranker_uses_configured_batch_size(documents):
    model = MockCrossEncoder([0.3, 0.9, 0.6])
    reranker = CrossEncoderReranker(model=model, batch_size=16)

    reranker.rerank("machine learning", documents)

    assert model.received_batch_size == 16


def test_reranker_empty_documents():
    reranker = CrossEncoderReranker(model=MockCrossEncoder([]))

    assert reranker.rerank("machine learning", []) == []


def test_reranker_rejects_empty_query(documents):
    reranker = CrossEncoderReranker(model=MockCrossEncoder([0.3, 0.9, 0.6]))

    with pytest.raises(ValueError):
        reranker.rerank("   ", documents)


def test_reranker_rejects_invalid_documents():
    reranker = CrossEncoderReranker(model=MockCrossEncoder([]))

    with pytest.raises(TypeError):
        reranker.rerank("query", "not a list")


def test_reranker_rejects_invalid_document_type():
    reranker = CrossEncoderReranker(model=MockCrossEncoder([]))

    with pytest.raises(TypeError):
        reranker.rerank("query", ["invalid document"])


def test_reranker_rejects_missing_document_text():
    reranker = CrossEncoderReranker(model=MockCrossEncoder([]))

    with pytest.raises(ValueError):
        reranker.rerank("query", [{"metadata": {}}])


def test_reranker_rejects_empty_document_text():
    reranker = CrossEncoderReranker(model=MockCrossEncoder([]))

    with pytest.raises(ValueError):
        reranker.rerank("query", [{"text": "   "}])


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_reranker_rejects_invalid_top_k(documents, top_k):
    reranker = CrossEncoderReranker(
        model=MockCrossEncoder([0.3, 0.9, 0.6])
    )

    with pytest.raises(ValueError):
        reranker.rerank("query", documents, top_k=top_k)


def test_reranker_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        CrossEncoderReranker(batch_size=0)


def test_reranker_rejects_invalid_model_name():
    with pytest.raises(ValueError):
        CrossEncoderReranker(model_name="   ")


def test_reranker_loads_model_lazily(monkeypatch, documents):

    calls = []

    class FakeCrossEncoder:
        def __init__(self, model_name):
            calls.append(model_name)

        def predict(self, pairs, batch_size, show_progress_bar):
            return np.array([0.5, 0.4, 0.3])

    monkeypatch.setattr(
        reranker_module,
        "CrossEncoder",
        FakeCrossEncoder
    )

    reranker = CrossEncoderReranker()

    assert calls == []

    reranker.rerank("query", documents)

    assert calls == ["cross-encoder/ms-marco-MiniLM-L-6-v2"]


def test_reranker_loads_model_only_once(monkeypatch, documents):

    calls = []

    class FakeCrossEncoder:
        def __init__(self, model_name):
            calls.append(model_name)

        def predict(self, pairs, batch_size, show_progress_bar):
            return np.array([0.5, 0.4, 0.3])

    monkeypatch.setattr(
        reranker_module,
        "CrossEncoder",
        FakeCrossEncoder
    )
    reranker = CrossEncoderReranker()

    reranker.rerank("query", documents)
    reranker.rerank("another query", documents)

    assert len(calls) == 1


def test_reranker_rejects_mismatched_score_count(documents):
    model = MockCrossEncoder([0.5])
    reranker = CrossEncoderReranker(model=model)

    with pytest.raises(ValueError):
        reranker.rerank("query", documents)
