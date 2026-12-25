
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    ndcg_at_k,
    evaluate_retrieval
)


def test_precision_at_k():
    assert precision_at_k(
        ["A", "B", "C", "D"],
        ["A", "C"],
        4
    ) == 0.5


def test_recall_at_k():
    assert recall_at_k(
        ["A", "B", "C"],
        ["A", "C", "D"],
        3
    ) == pytest.approx(2 / 3)


def test_hit_rate_at_k():
    assert hit_rate_at_k(
        ["A", "B", "C"],
        ["C"],
        3
    ) == 1.0


def test_hit_rate_when_no_relevant_document():
    assert hit_rate_at_k(
        ["A", "B"],
        ["C"],
        2
    ) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(
        ["A", "B", "C"],
        ["C"]
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_when_no_match():
    assert reciprocal_rank(
        ["A", "B"],
        ["C"]
    ) == 0.0


def test_ndcg_at_k():
    assert ndcg_at_k(
        ["A", "B", "C"],
        ["A", "C"],
        3
    ) == pytest.approx(0.9197, abs=0.0001)


def test_evaluate_retrieval():
    results = evaluate_retrieval(
        ["A", "B", "C"],
        ["A", "C"],
        k=3
    )

    assert "precision@3" in results
    assert "recall@3" in results
    assert "hit_rate@3" in results
    assert "mrr" in results
    assert "ndcg@3" in results


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["A"], ["A"], 0)


def test_empty_relevant_documents():
    with pytest.raises(ValueError):
        recall_at_k(["A"], [], 5)


def test_duplicate_retrieved_documents():
    assert precision_at_k(
        ["A", "A", "B"],
        ["A", "B"],
        3
    ) == pytest.approx(2 / 3)
