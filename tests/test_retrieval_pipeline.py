
from types import SimpleNamespace

import pytest

from src.pipeline.retrieval import RetrievalPipeline
from src.vector_store.store import FAISSVectorStore


class FakeEmbedder:

    def embed(self, texts):
        vectors = {
            "cats purr softly": [1.0, 0.0, 0.0],
            "dogs bark loudly": [0.0, 1.0, 0.0],
            "cats sleep often": [0.9, 0.1, 0.0],
            "cats": [1.0, 0.0, 0.0],
            "dogs": [0.0, 1.0, 0.0]
        }

        return [vectors[text] for text in texts]


@pytest.fixture
def retrieval_pipeline():

    embedder = FakeEmbedder()
    vector_store = FAISSVectorStore(dimension=3)

    chunks = [
        {
            "text": "cats purr softly",
            "metadata": {"chunk_id": "1"}
        },
        {
            "text": "dogs bark loudly",
            "metadata": {"chunk_id": "2"}
        },
        {
            "text": "cats sleep often",
            "metadata": {"chunk_id": "3"}
        }
    ]

    embeddings = embedder.embed(
        [chunk["text"] for chunk in chunks]
    )

    vector_store.add(chunks, embeddings)

    ingestion_pipeline = SimpleNamespace(
        embedder=embedder,
        vector_store=vector_store
    )

    return RetrievalPipeline(ingestion_pipeline)


def test_pipeline_registers_all_retrievers(retrieval_pipeline):

    assert retrieval_pipeline.registry.list_retrievers() == [
        "dense",
        "hybrid",
        "mmr",
        "sparse"
    ]


@pytest.mark.parametrize(
    "method",
    ["dense", "sparse", "hybrid", "mmr"]
)
def test_all_retrieval_methods_return_results(
    retrieval_pipeline,
    method
):

    results = retrieval_pipeline.retrieve(
        query="cats",
        method=method,
        top_k=2
    )

    assert len(results) == 2

    for result in results:
        assert isinstance(result["text"], str)
        assert isinstance(result["metadata"], dict)
        assert isinstance(result["score"], float)
        assert "retrieval_method" in result


def test_default_method_is_hybrid(retrieval_pipeline):

    results = retrieval_pipeline.retrieve("cats")

    assert results
    assert all(
        result["retrieval_method"] == "hybrid"
        for result in results
    )


def test_invalid_method_raises_error(retrieval_pipeline):

    with pytest.raises(KeyError):
        retrieval_pipeline.retrieve(
            query="cats",
            method="unknown"
        )


def test_pipeline_rejects_missing_ingestion_pipeline():

    with pytest.raises(ValueError):
        RetrievalPipeline(None)


def test_pipeline_rejects_empty_vector_store():

    ingestion_pipeline = SimpleNamespace(
        embedder=FakeEmbedder(),
        vector_store=FAISSVectorStore(dimension=3)
    )

    with pytest.raises(RuntimeError):
        RetrievalPipeline(ingestion_pipeline)


class FakeReranker:

    def __init__(self):
        self.called = False
        self.received_documents = []

    def rerank(self, query, documents, top_k=5):
        self.called = True
        self.received_documents = documents

        return documents[:top_k]


def test_reranking_is_disabled_by_default(retrieval_pipeline):

    assert retrieval_pipeline.reranker is None


def test_reranking_requires_enabled_reranker(retrieval_pipeline):

    with pytest.raises(RuntimeError):
        retrieval_pipeline.retrieve(
            query="cats",
            rerank=True
        )


def test_reranking_is_applied_when_enabled():

    embedder = FakeEmbedder()
    vector_store = FAISSVectorStore(dimension=3)

    chunks = [
        {"text": "cats purr softly", "metadata": {"chunk_id": "1"}},
        {"text": "dogs bark loudly", "metadata": {"chunk_id": "2"}},
        {"text": "cats sleep often", "metadata": {"chunk_id": "3"}}
    ]

    vector_store.add(
        chunks,
        embedder.embed([chunk["text"] for chunk in chunks])
    )

    fake_reranker = FakeReranker()

    ingestion_pipeline = SimpleNamespace(
        embedder=embedder,
        vector_store=vector_store
    )

    pipeline = RetrievalPipeline(
        ingestion_pipeline,
        reranker=fake_reranker
    )

    results = pipeline.retrieve(
        query="cats",
        method="dense",
        top_k=1,
        rerank=True,
        fetch_k=3
    )

    assert fake_reranker.called
    assert len(fake_reranker.received_documents) == 3
    assert len(results) == 1


def test_reranking_can_be_enabled_explicitly():

    embedder = FakeEmbedder()
    vector_store = FAISSVectorStore(dimension=3)

    chunks = [
        {"text": "cats purr softly", "metadata": {"chunk_id": "1"}}
    ]

    vector_store.add(chunks, embedder.embed(["cats purr softly"]))

    fake_reranker = FakeReranker()

    ingestion_pipeline = SimpleNamespace(
        embedder=embedder,
        vector_store=vector_store
    )

    pipeline = RetrievalPipeline(
        ingestion_pipeline,
        enable_reranking=True,
        reranker=fake_reranker
    )

    assert pipeline.reranker is fake_reranker
