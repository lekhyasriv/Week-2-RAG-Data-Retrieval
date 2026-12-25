
import json
from pathlib import Path

from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.retrieval import RetrievalPipeline
from src.evaluation.runner import RetrievalEvaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_DIR = PROJECT_ROOT / "data" / "evaluation" / "corpus"
QUERIES_FILE = PROJECT_ROOT / "data" / "evaluation" / "queries.json"
RESULTS_FILE = PROJECT_ROOT / "data" / "evaluation" / "benchmark_results.json"


def main():

    print("\nPreparing evaluation corpus...")

    ingestion_pipeline = IngestionPipeline(
        strategy="recursive",
        chunk_size=500,
        overlap=50
    )

    documents = sorted(CORPUS_DIR.glob("*.txt"))

    if not documents:
        raise FileNotFoundError(
            f"No evaluation documents found in {CORPUS_DIR}"
        )

    total_chunks = 0

    for document in documents:
        result = ingestion_pipeline.ingest(document)
        total_chunks += result["total_chunks"]

        print(
            f"Ingested {document.name}: "
            f"{result['total_chunks']} chunks"
        )

    print("\nInitializing retrieval pipeline...")

    retrieval_pipeline = RetrievalPipeline(
        ingestion_pipeline=ingestion_pipeline
    )

    evaluator = RetrievalEvaluator(retrieval_pipeline)
    queries = evaluator.load_queries(QUERIES_FILE)

    methods = ["dense", "sparse", "hybrid", "mmr"]
    top_k = 3

    print(f"Loaded {len(queries)} evaluation queries.")
    print("\nRunning retrieval benchmarks...")

    results = evaluator.evaluate(
        queries=queries,
        methods=methods,
        top_k=top_k
    )

    evaluator.print_results(results)

    output = {
        "configuration": {
            "corpus_documents": len(documents),
            "total_chunks": total_chunks,
            "query_count": len(queries),
            "retrieval_methods": methods,
            "top_k": top_k,
            "chunking_strategy": "recursive",
            "chunk_size": 500,
            "overlap": 50
        },
        "results": results
    }

    RESULTS_FILE.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8"
    )

    print(f"\nBenchmark results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
