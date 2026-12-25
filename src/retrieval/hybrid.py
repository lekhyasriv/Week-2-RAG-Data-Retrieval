
from src.retrieval.base import BaseRetriever


class HybridRetriever(BaseRetriever):
    def __init__(self, dense_retriever, sparse_retriever, rrf_k: int = 60):
        if dense_retriever is None or sparse_retriever is None:
            raise ValueError("Both retrievers are required.")

        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        dense_results = self.dense_retriever.retrieve(query, top_k=top_k)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=top_k)

        fused_results = {}

        for results in (dense_results, sparse_results):
            for rank, document in enumerate(results, start=1):
                key = (
                    document["metadata"].get("chunk_id"),
                    document["text"]
                )

                if key not in fused_results:
                    fused_results[key] = {
                        **document,
                        "score": 0.0,
                        "retrieval_method": "hybrid"
                    }

                fused_results[key]["score"] += 1 / (self.rrf_k + rank)

        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results[:top_k]
