
from src.retrieval.base import BaseRetriever


class RetrieverRegistry:
    def __init__(self):
        self._retrievers = {}

    def register(self, name: str, retriever: BaseRetriever):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Retriever name cannot be empty.")

        if not isinstance(retriever, BaseRetriever):
            raise TypeError("Retriever must inherit from BaseRetriever.")

        key = name.strip().lower()

        if key in self._retrievers:
            raise ValueError(f"Retriever '{key}' is already registered.")

        self._retrievers[key] = retriever

    def get(self, name: str) -> BaseRetriever:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Retriever name cannot be empty.")

        key = name.strip().lower()

        if key not in self._retrievers:
            raise KeyError(f"Retriever '{key}' is not registered.")

        return self._retrievers[key]

    def list_retrievers(self) -> list[str]:
        return sorted(self._retrievers.keys())

    def unregister(self, name: str):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Retriever name cannot be empty.")

        key = name.strip().lower()

        if key not in self._retrievers:
            raise KeyError(f"Retriever '{key}' is not registered.")

        del self._retrievers[key]
