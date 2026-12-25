
import numpy as np

from src.retrieval.base import BaseRetriever


class MMRRetriever(BaseRetriever):
    def __init__(
        self,
        embedder,
        vector_store,
        lambda_mult: float = 0.5,
        fetch_k: int = 20
    ):
        if embedder is None or vector_store is None:
            raise ValueError("Embedder and vector store are required.")

        if (
            not isinstance(lambda_mult, (int, float))
            or isinstance(lambda_mult, bool)
            or not 0 <= lambda_mult <= 1
        ):
            raise ValueError("lambda_mult must be between 0 and 1.")

        if (
            not isinstance(fetch_k, int)
            or isinstance(fetch_k, bool)
            or fetch_k <= 0
        ):
            raise ValueError("fetch_k must be a positive integer.")

        self.embedder = embedder
        self.vector_store = vector_store
        self.lambda_mult = float(lambda_mult)
        self.fetch_k = fetch_k

    @staticmethod
    def _cosine_similarity(vector_a, vector_b):
        vector_a = np.asarray(vector_a, dtype=np.float32)
        vector_b = np.asarray(vector_b, dtype=np.float32)

        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)

        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cannot compare zero vectors.")

        return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        query_embedding = np.asarray(
            self.embedder.embed([query])[0],
            dtype=np.float32
        )

        if query_embedding.ndim != 1 or not np.all(np.isfinite(query_embedding)):
            raise ValueError("Query embedding must be a finite 1D vector.")

        if np.linalg.norm(query_embedding) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        candidate_count = min(self.fetch_k, self.vector_store.index.ntotal)

        if candidate_count == 0:
            return []

        candidates = self.vector_store.search(
            query_embedding,
            top_k=candidate_count
        )

        if not candidates:
            return []

        document_embeddings = self.embedder.embed(
            [document["text"] for document in candidates]
        )

        if len(document_embeddings) != len(candidates):
            raise ValueError("Embedding count does not match candidate count.")

        document_embeddings = np.asarray(
            document_embeddings,
            dtype=np.float32
        )

        if (
            document_embeddings.ndim != 2
            or document_embeddings.shape[1] != len(query_embedding)
            or not np.all(np.isfinite(document_embeddings))
        ):
            raise ValueError(
                "Invalid candidate embedding dimensions or values.")

        if np.any(np.linalg.norm(document_embeddings, axis=1) == 0):
            raise ValueError(
                "Candidate embeddings cannot contain zero vectors.")

        selected_indices = []
        remaining_indices = list(range(len(candidates)))

        while remaining_indices and len(selected_indices) < top_k:
            best_index = None
            best_score = float("-inf")

            for index in remaining_indices:
                relevance = self._cosine_similarity(
                    query_embedding,
                    document_embeddings[index]
                )

                if selected_indices:
                    diversity_penalty = max(
                        self._cosine_similarity(
                            document_embeddings[index],
                            document_embeddings[selected]
                        )
                        for selected in selected_indices
                    )
                else:
                    diversity_penalty = 0.0

                mmr_score = (
                    self.lambda_mult * relevance
                    - (1 - self.lambda_mult) * diversity_penalty
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_index = index

            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

        results = []

        for index in selected_indices:
            result = dict(candidates[index])
            result["score"] = float(
                self._cosine_similarity(
                    query_embedding,
                    document_embeddings[index]
                )
            )
            result["retrieval_method"] = "mmr"
            results.append(result)

        return results
