"""Deterministic, dependency-free retrieval metrics for saved RAG rankings."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _validate_ranking(ranking: Sequence[int]) -> list[int]:
    if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
        raise ValueError("ranking must be a sequence of chunk IDs")
    result = list(ranking)
    if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in result):
        raise ValueError("ranking chunk IDs must be positive integers")
    if len(result) != len(set(result)):
        raise ValueError("ranking must not contain duplicate chunk IDs")
    return result


def _validate_grades(relevance: Mapping[int, Real]) -> dict[int, float]:
    if not isinstance(relevance, Mapping):
        raise ValueError("relevance must map chunk IDs to grades")
    grades: dict[int, float] = {}
    for chunk_id, grade in relevance.items():
        if isinstance(chunk_id, bool) or not isinstance(chunk_id, int) or chunk_id <= 0:
            raise ValueError("relevance chunk IDs must be positive integers")
        if isinstance(grade, bool) or not isinstance(grade, Real):
            raise ValueError("relevance grades must be finite non-negative numbers")
        value = float(grade)
        if not math.isfinite(value) or value < 0:
            raise ValueError("relevance grades must be finite non-negative numbers")
        grades[chunk_id] = value
    return grades


def recall_at_k(ranking: Sequence[int], relevance: Mapping[int, Real], k: int) -> float:
    """Relevant retrieved / all positively labeled chunks; zero if none are labeled."""
    _validate_k(k)
    ranked = _validate_ranking(ranking)
    grades = _validate_grades(relevance)
    relevant = {chunk_id for chunk_id, grade in grades.items() if grade > 0}
    return len(relevant.intersection(ranked[:k])) / len(relevant) if relevant else 0.0


def precision_at_k(ranking: Sequence[int], relevance: Mapping[int, Real], k: int) -> float:
    """Relevant retrieved / k; missing result slots count as non-relevant."""
    _validate_k(k)
    ranked = _validate_ranking(ranking)
    grades = _validate_grades(relevance)
    return sum(grades.get(chunk_id, 0) > 0 for chunk_id in ranked[:k]) / k


def mean_reciprocal_rank(ranking: Sequence[int], relevance: Mapping[int, Real]) -> float:
    """Reciprocal rank of the first positively labeled result, or zero."""
    ranked = _validate_ranking(ranking)
    grades = _validate_grades(relevance)
    for rank, chunk_id in enumerate(ranked, start=1):
        if grades.get(chunk_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[int], relevance: Mapping[int, Real], k: int) -> float:
    """nDCG with gain 2**grade - 1 and discount log2(rank + 1), ranks from 1."""
    _validate_k(k)
    ranked = _validate_ranking(ranking)
    grades = _validate_grades(relevance)

    def dcg(values: Sequence[float]) -> float:
        return sum((2.0**grade - 1.0) / math.log2(rank + 1) for rank, grade in enumerate(values, 1))

    actual = dcg([grades.get(chunk_id, 0.0) for chunk_id in ranked[:k]])
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def candidate_recall_at_k(
    vector_candidates: Sequence[int],
    lexical_candidates: Sequence[int],
    relevance: Mapping[int, Real],
    k: int,
) -> float:
    """Recall among the union of saved vector and lexical candidates at cutoff k."""
    _validate_k(k)
    vector = _validate_ranking(vector_candidates)
    lexical = _validate_ranking(lexical_candidates)
    grades = _validate_grades(relevance)
    relevant = {chunk_id for chunk_id, grade in grades.items() if grade > 0}
    candidates = set(vector[:k]) | set(lexical[:k])
    return len(relevant.intersection(candidates)) / len(relevant) if relevant else 0.0


def evaluate_question(
    ranking: Sequence[int],
    relevance: Mapping[int, Real],
    *,
    answerable: bool,
    candidate_lists: tuple[Sequence[int], Sequence[int]] | None = None,
    cutoffs: Sequence[int] = (3, 5),
) -> dict[str, Any]:
    """Return retrieval metrics for answerable questions; unanswerable has no relevance metrics."""
    if not isinstance(answerable, bool):
        raise ValueError("answerable must be a boolean")
    ranked = _validate_ranking(ranking)
    grades = _validate_grades(relevance)
    if not answerable:
        if grades:
            raise ValueError("unanswerable questions must not have relevance labels")
        return {"answerable": False, "retrieved_count": len(ranked), "retrieved_any": bool(ranked), "metrics": None}
    if not any(grade > 0 for grade in grades.values()):
        raise ValueError("answerable questions must have at least one relevant label")
    metrics: dict[str, Any] = {
        f"recall@{k}": recall_at_k(ranked, grades, k) for k in cutoffs
    }
    metrics.update({f"precision@{k}": precision_at_k(ranked, grades, k) for k in cutoffs})
    metrics["mrr"] = mean_reciprocal_rank(ranked, grades)
    metrics["ndcg@5"] = ndcg_at_k(ranked, grades, 5)
    if candidate_lists is not None:
        if not isinstance(candidate_lists, tuple) or len(candidate_lists) != 2:
            raise ValueError("candidate_lists must be a (vector, lexical) tuple")
        for k in (20, 50):
            metrics[f"candidate_recall@{k}"] = candidate_recall_at_k(
                candidate_lists[0], candidate_lists[1], grades, k
            )
    return {"answerable": True, "retrieved_count": len(ranked), "retrieved_any": bool(ranked), "metrics": metrics}


def macro_average(question_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Unweighted mean of metric values for answerable question results only."""
    answerable = [item for item in question_results if item.get("answerable") is True]
    if not answerable:
        return {}
    keys = sorted({key for item in answerable for key in (item.get("metrics") or {})})
    return {
        key: sum(float(item["metrics"][key]) for item in answerable if key in item["metrics"])
        / sum(key in (item.get("metrics") or {}) for item in answerable)
        for key in keys
        if any(key in (item.get("metrics") or {}) for item in answerable)
    }
