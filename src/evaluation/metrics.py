
import math


def _validate_inputs(retrieved_ids, relevant_ids, k):

    if not isinstance(retrieved_ids, list):
        raise TypeError("Retrieved IDs must be a list.")

    if not isinstance(relevant_ids, (list, set)):
        raise TypeError("Relevant IDs must be a list or set.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if not relevant_ids:
        raise ValueError("Relevant IDs cannot be empty.")

    if any(item is None for item in retrieved_ids):
        raise ValueError("Retrieved IDs cannot contain None.")

    if any(item is None for item in relevant_ids):
        raise ValueError("Relevant IDs cannot contain None.")


def _unique_in_order(items):
    return list(dict.fromkeys(items))


def precision_at_k(retrieved_ids, relevant_ids, k=5):

    _validate_inputs(retrieved_ids, relevant_ids, k)

    retrieved = _unique_in_order(retrieved_ids[:k])
    relevant = set(relevant_ids)

    relevant_count = sum(
        item in relevant for item in retrieved
    )

    return relevant_count / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):

    _validate_inputs(retrieved_ids, relevant_ids, k)

    retrieved = _unique_in_order(retrieved_ids[:k])
    relevant = set(relevant_ids)

    relevant_count = sum(
        item in relevant for item in retrieved
    )

    return relevant_count / len(relevant)


def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):

    _validate_inputs(retrieved_ids, relevant_ids, k)

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return float(bool(retrieved & relevant))


def reciprocal_rank(retrieved_ids, relevant_ids):

    _validate_inputs(retrieved_ids, relevant_ids, 1)

    relevant = set(relevant_ids)

    for rank, document_id in enumerate(
        _unique_in_order(retrieved_ids),
        start=1
    ):
        if document_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k=5):

    _validate_inputs(retrieved_ids, relevant_ids, k)

    relevant = set(relevant_ids)
    retrieved = _unique_in_order(retrieved_ids[:k])

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, document_id in enumerate(retrieved, start=1)
        if document_id in relevant
    )

    ideal_count = min(k, len(relevant))

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(retrieved_ids, relevant_ids, k=5):

    return {
        f"precision@{k}": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"recall@{k}": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"hit_rate@{k}": hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "mrr": reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
        f"ndcg@{k}": ndcg_at_k(
            retrieved_ids, relevant_ids, k
        )
    }
