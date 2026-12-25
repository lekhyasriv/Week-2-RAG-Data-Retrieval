
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.mmr import MMRRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.registry import RetrieverRegistry


class RetrievalPipeline:

    def __init__(
        self,
        ingestion_pipeline,
        enable_reranking: bool = False,
        reranker=None
    ):

        if ingestion_pipeline is None:
            raise ValueError("Ingestion pipeline is required.")

        if ingestion_pipeline.vector_store is None:
            raise RuntimeError(
                "No indexed documents found. Ingest or load documents first."
            )

        self.ingestion_pipeline = ingestion_pipeline
        self.embedder = ingestion_pipeline.embedder
        self.vector_store = ingestion_pipeline.vector_store

        documents = self.vector_store.documents

        if not documents:
            raise RuntimeError("The vector store contains no documents.")

        self.reranker = reranker

        if enable_reranking and self.reranker is None:
            self.reranker = CrossEncoderReranker()

        self.registry = RetrieverRegistry()

        self.registry.register(
            "dense",
            DenseRetriever(self.embedder, self.vector_store)
        )

        self.registry.register(
            "sparse",
            SparseRetriever(documents)
        )

        self.registry.register(
            "hybrid",
            HybridRetriever(
                self.registry.get("dense"),
                self.registry.get("sparse")
            )
        )

        self.registry.register(
            "mmr",
            MMRRetriever(self.embedder, self.vector_store)
        )

    def retrieve(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        fetch_k: int = 20
    ) -> list[dict]:

        retriever = self.registry.get(method)

        if (
            not isinstance(fetch_k, int)
            or isinstance(fetch_k, bool)
            or fetch_k <= 0
        ):
            raise ValueError("fetch_k must be a positive integer.")

        if rerank and self.reranker is None:
            raise RuntimeError(
                "Reranking is disabled. Initialize the pipeline "
                "with enable_reranking=True or provide a reranker."
            )

        retrieval_k = max(top_k, fetch_k) if rerank else top_k

        results = retriever.retrieve(
            query,
            top_k=retrieval_k
        )

        if rerank:
            results = self.reranker.rerank(
                query,
                results,
                top_k=top_k
            )

        return results
