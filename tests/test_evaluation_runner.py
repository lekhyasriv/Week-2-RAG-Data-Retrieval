import json
import pytest

from src.evaluation.runner import RetrievalEvaluator


class FakeRetrievalPipeline:

    def retrieve(self, query, method="hybrid", top_k=5):
        results = {
            "dense": [
                {
                    "text": "RAG retrieves relevant context.",
                    "metadata": {
                        "file_name": "rag_basics.txt",
                        "chunk_id": 0
                    },
                    "score": 0.9
                }
            ],
            "sparse": [
                {
                    "text": "RAG retrieves relevant context.",
                    "metadata": {
                        "file_name": "rag_basics.txt",
                        "chunk_id": 0
                    },
                    "score": 2.5
                }
            ],
            "hybrid": [
                {
                    "text": "RAG retrieves relevant context.",
                    "metadata": {
                        "file_name": "rag_basics.txt",
                        "chunk_id": 0
                    },
                    "score": 0.03
                }
            ],
            "mmr": [
                {
                    "text": "RAG retrieves relevant context.",
                    "metadata": {
                        "file_name": "rag_basics.txt",
                        "chunk_id": 0
                    },
                    "score": 0.85
                }
            ]
        }

        return results[method][:top_k]


@pytest.fixture
def evaluator():
    return RetrievalEvaluator(FakeRetrievalPipeline())


def test_evaluator_requires_pipeline():
    with pytest.raises(ValueError):
        RetrievalEvaluator(None)


def test_get_chunk_id():
    result = {
        "metadata": {
            "file_name": "rag_basics.txt",
            "chunk_id": 0
        }
    }

    assert RetrievalEvaluator._get_chunk_id(result) == "rag_basics.txt:0"


def test_get_chunk_id_missing_metadata():
    with pytest.raises(ValueError):
        RetrievalEvaluator._get_chunk_id({"metadata": {}})


def test_load_queries(tmp_path):
    query_file = tmp_path / "queries.json"

    data = [
        {
            "query": "What is RAG?",
            "relevant_chunk_ids": ["rag_basics.txt:0"]
        }
    ]

    query_file.write_text(json.dumps(data), encoding="utf-8")

    queries = RetrievalEvaluator.load_queries(query_file)

    assert len(queries) == 1
    assert queries[0]["query"] == "What is RAG?"


def test_load_queries_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        RetrievalEvaluator.load_queries(tmp_path / "missing.json")


def test_load_queries_invalid_json(tmp_path):
    query_file = tmp_path / "queries.json"
    query_file.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        RetrievalEvaluator.load_queries(query_file)


def test_load_queries_empty_dataset(tmp_path):
    query_file = tmp_path / "queries.json"
    query_file.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError):
        RetrievalEvaluator.load_queries(query_file)


def test_evaluate_all_methods(evaluator):
    queries = [
        {
            "query": "What is RAG?",
            "relevant_chunk_ids": ["rag_basics.txt:0"]
        }
    ]

    results = evaluator.evaluate(queries)

    assert set(results) == {"dense", "sparse", "hybrid", "mmr"}

    for method_results in results.values():
        assert method_results["precision@3"] == pytest.approx(1 / 3)
        assert method_results["recall@3"] == 1.0
        assert method_results["hit_rate@3"] == 1.0
        assert method_results["mrr"] == 1.0
        assert method_results["ndcg@3"] == 1.0
        assert method_results["avg_latency_seconds"] >= 0


def test_evaluate_custom_methods(evaluator):
    queries = [
        {
            "query": "What is RAG?",
            "relevant_chunk_ids": ["rag_basics.txt:0"]
        }
    ]

    results = evaluator.evaluate(
        queries,
        methods=["dense"]
    )

    assert list(results) == ["dense"]


def test_evaluate_invalid_top_k(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate(
            [{"query": "test", "relevant_chunk_ids": ["id"]}],
            top_k=0
        )


def test_evaluate_empty_queries(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate([])


def test_print_results(capsys):
    results = {
        "dense": {
            "precision@3": 0.5,
            "recall@3": 0.8,
            "avg_latency_seconds": 0.01
        }
    }

    RetrievalEvaluator.print_results(results)

    output = capsys.readouterr().out

    assert "RETRIEVAL EVALUATION RESULTS" in output
    assert "DENSE" in output
    assert "precision@3" in output
