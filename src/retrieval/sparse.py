
import re
from rank_bm25 import BM25Okapi

from src.retrieval.base import BaseRetriever


class SparseRetriever(BaseRetriever):
    def __init__(self, documents: list[dict]):
        if not isinstance(documents, list):
            raise TypeError("Documents must be a list.")

        if not documents:
            raise ValueError("Documents cannot be empty.")

        self.documents = documents
        self.tokenized_corpus = []

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary.")

            if not isinstance(document.get("text"), str):
                raise ValueError(
                    "Each document must contain text as a string.")

            if not document["text"].strip():
                raise ValueError("Document text cannot be empty.")

            self.tokenized_corpus.append(
                self._tokenize(document["text"])
            )

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        results = []

        for index in ranked_indices:
            document = self.documents[index]

            results.append({
                "text": document["text"],
                "metadata": document.get("metadata", {}),
                "score": float(scores[index]),
                "retrieval_method": "sparse"
            })

        return results
