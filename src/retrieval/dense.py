
from src.retrieval.base import BaseRetriever


class DenseRetriever(BaseRetriever):

    def __init__(self, embedder, vector_store):

        if embedder is None:
            raise ValueError("Embedder cannot be None.")

        if vector_store is None:
            raise ValueError("Vector store cannot be None.")

        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_embedding = self.embedder.embed([query])[0]

        results = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        for result in results:
            result["retrieval_method"] = "dense"

        return results
