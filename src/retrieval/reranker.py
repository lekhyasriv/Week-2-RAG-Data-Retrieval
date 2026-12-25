
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model=None,
        batch_size: int = 32
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model

    def _load_model(self):
        if self._model is None:
            self._model = CrossEncoder(self.model_name)

        return self._model

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if not documents:
            return []

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary.")

            if not isinstance(document.get("text"), str):
                raise ValueError(
                    "Each document must contain text as a string.")

            if not document["text"].strip():
                raise ValueError("Document text cannot be empty.")

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self._load_model().predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        if len(scores) != len(documents):
            raise ValueError("Score count does not match document count.")

        ranked_documents = []

        for document, score in zip(documents, scores):
            result = dict(document)
            result["score"] = float(score)
            result["retrieval_method"] = "cross_encoder"
            ranked_documents.append(result)

        ranked_documents.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_documents[:top_k]
