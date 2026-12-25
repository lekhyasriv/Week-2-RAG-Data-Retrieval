
import pytest

from src.retrieval.base import BaseRetriever
from src.retrieval.registry import RetrieverRegistry


class MockRetriever(BaseRetriever):
    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        return [{"text": "Mock result"}]


@pytest.fixture
def registry():
    return RetrieverRegistry()


@pytest.fixture
def retriever():
    return MockRetriever()


def test_register_retriever(registry, retriever):
    registry.register("dense", retriever)
    assert registry.get("dense") is retriever


def test_register_normalizes_name(registry, retriever):
    registry.register(" Dense ", retriever)
    assert registry.get("dense") is retriever


def test_register_rejects_empty_name(registry, retriever):
    with pytest.raises(ValueError):
        registry.register("   ", retriever)


def test_register_rejects_invalid_retriever(registry):
    with pytest.raises(TypeError):
        registry.register("dense", "not a retriever")


def test_register_rejects_duplicate_name(registry, retriever):
    registry.register("dense", retriever)
    with pytest.raises(ValueError):
        registry.register("dense", retriever)


def test_get_retriever(registry, retriever):
    registry.register("sparse", retriever)
    assert isinstance(registry.get("sparse"), BaseRetriever)


def test_get_rejects_unknown_name(registry):
    with pytest.raises(KeyError):
        registry.get("unknown")


def test_get_rejects_empty_name(registry):
    with pytest.raises(ValueError):
        registry.get("   ")


def test_list_retrievers(registry):
    registry.register("sparse", MockRetriever())
    registry.register("dense", MockRetriever())
    registry.register("hybrid", MockRetriever())

    assert registry.list_retrievers() == ["dense", "hybrid", "sparse"]


def test_list_empty_registry(registry):
    assert registry.list_retrievers() == []


def test_unregister_retriever(registry, retriever):
    registry.register("dense", retriever)
    registry.unregister("dense")
    assert registry.list_retrievers() == []


def test_unregister_unknown_retriever(registry):
    with pytest.raises(KeyError):
        registry.unregister("unknown")


def test_unregister_rejects_empty_name(registry):
    with pytest.raises(ValueError):
        registry.unregister("   ")


def test_unregister_does_not_affect_other_retrievers(registry):
    dense = MockRetriever()
    sparse = MockRetriever()

    registry.register("dense", dense)
    registry.register("sparse", sparse)
    registry.unregister("dense")

    assert registry.get("sparse") is sparse
    assert registry.list_retrievers() == ["sparse"]
