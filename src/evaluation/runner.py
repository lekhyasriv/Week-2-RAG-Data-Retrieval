
import json
import time
from pathlib import Path

from src.evaluation.metrics import evaluate_retrieval


class RetrievalEvaluator:

    def __init__(self, retrieval_pipeline):
        if retrieval_pipeline is None:
            raise ValueError("Retrieval pipeline is required.")

        self.retrieval_pipeline = retrieval_pipeline

    @staticmethod
    def _get_chunk_id(result: dict) -> str:
        metadata = result.get("metadata", {})

        file_name = metadata.get("file_name")
        chunk_id = metadata.get("chunk_id")

        if file_name is None or chunk_id is None:
            raise ValueError(
                "Retrieved result is missing file_name or chunk_id metadata."
            )

        return f"{file_name}:{chunk_id}"

    @staticmethod
    def load_queries(file_path: str | Path) -> list[dict]:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Evaluation dataset not found: {file_path}"
            )

        with file_path.open(encoding="utf-8") as file:
            queries = json.load(file)

        if not isinstance(queries, list) or not queries:
            raise ValueError("Evaluation dataset must be a non-empty list.")

        for item in queries:
            if not isinstance(item, dict):
                raise ValueError(
                    "Every evaluation entry must be a dictionary.")

            if not isinstance(item.get("query"), str) or not item["query"].strip():
                raise ValueError("Every entry must contain a valid query.")

            relevant_ids = item.get("relevant_chunk_ids")

            if not isinstance(relevant_ids, list) or not relevant_ids:
                raise ValueError(
                    "Every query must contain relevant_chunk_ids."
                )

        return queries

    def evaluate(
        self,
        queries: list[dict],
        methods: list[str] | None = None,
        top_k: int = 3
    ) -> dict:

        if not isinstance(queries, list) or not queries:
            raise ValueError("Queries must be a non-empty list.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        methods = methods or ["dense", "sparse", "hybrid", "mmr"]

        if not isinstance(methods, list) or not methods:
            raise ValueError("Methods must be a non-empty list.")

        results = {}

        for method in methods:
            query_metrics = []
            latencies = []

            for item in queries:
                query = item["query"]
                relevant_ids = item["relevant_chunk_ids"]

                start_time = time.perf_counter()

                retrieved = self.retrieval_pipeline.retrieve(
                    query=query,
                    method=method,
                    top_k=top_k
                )

                latency = time.perf_counter() - start_time
                latencies.append(latency)

                retrieved_ids = [
                    self._get_chunk_id(result)
                    for result in retrieved
                ]

                metrics = evaluate_retrieval(
                    retrieved_ids,
                    relevant_ids,
                    k=top_k
                )

                query_metrics.append(metrics)

            metric_names = query_metrics[0].keys()

            averages = {
                name: sum(item[name] for item in query_metrics)
                / len(query_metrics)
                for name in metric_names
            }

            averages["avg_latency_seconds"] = (
                sum(latencies) / len(latencies)
            )

            results[method] = averages

        return results

    @staticmethod
    def print_results(results: dict) -> None:
        if not results:
            raise ValueError("No evaluation results to display.")

        metric_names = list(next(iter(results.values())).keys())

        headers = ["Method"] + list(metric_names)

        rows = []

        for method, metrics in results.items():
            rows.append(
                [method.upper()]
                + [f"{metrics[name]:.4f}" for name in metric_names]
            )

        widths = [
            max(len(str(row[index])) for row in [headers] + rows)
            for index in range(len(headers))
        ]

        header_line = " | ".join(
            str(value).ljust(widths[index])
            for index, value in enumerate(headers)
        )

        separator = "-+-".join("-" * width for width in widths)

        print("\nRETRIEVAL EVALUATION RESULTS")
        print("=" * len(header_line))
        print(header_line)
        print(separator)

        for row in rows:
            print(
                " | ".join(
                    str(value).ljust(widths[index])
                    for index, value in enumerate(row)
                )
            )

        print("=" * len(header_line))
