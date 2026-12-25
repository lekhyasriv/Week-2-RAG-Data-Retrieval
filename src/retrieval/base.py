
from abc import ABC, abstractmethod


class BaseRetriever(ABC):

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:
        """
        Retrieve the most relevant document chunks.

        Args:
            query: User search query.
            top_k: Maximum number of results.

        Returns:
            A list of retrieved chunks containing:
            text, metadata, score and retrieval_method.
        """
        pass
