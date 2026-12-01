"""Recalculate saved retrieval metrics without accessing application services."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from retrieval_metrics import evaluate_question, macro_average


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "experiments" / "task-3.1c" / "baseline-v1.1.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "offline-evaluation-v1.json"
EXPECTED_DATASET = "knowflow-rerank-baseline-v1.1"


def _ranking_ids(rows: Any, query_id: str, name: str) -> list[int]:
    if not isinstance(rows, list):
        raise ValueError(f"{query_id}: {name} must be a list")
    ids: list[int] = []
    for row in rows:
        if not isinstance(row, dict) or isinstance(row.get("chunk_id"), bool) or not isinstance(row.get("chunk_id"), int):
            raise ValueError(f"{query_id}: malformed {name} row")
        ids.append(row["chunk_id"])
    if len(ids) != len(set(ids)):
        raise ValueError(f"{query_id}: duplicate IDs in {name}")
    ranks = [row.get("rank") for row in rows]
    if ranks != list(range(1, len(rows) + 1)):
        raise ValueError(f"{query_id}: {name} ranks are not sequential and one-based")
    return ids


def validate_baseline(data: Any) -> None:
    if not isinstance(data, dict) or data.get("dataset_version") != EXPECTED_DATASET:
        raise ValueError(f"Expected dataset_version {EXPECTED_DATASET}")
    queries = data.get("queries")
    if not isinstance(queries, list) or len(queries) != 11:
        raise ValueError("Baseline must contain exactly 11 queries")
    chunks = data.get("candidate_chunks")
    if not isinstance(chunks, list):
        raise ValueError("candidate_chunks must be a list")
    chunk_docs: dict[int, int] = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Malformed candidate chunk metadata")
        chunk_id, doc_id = chunk.get("chunk_id"), chunk.get("document_id")
        if (isinstance(chunk_id, bool) or not isinstance(chunk_id, int)
                or isinstance(doc_id, bool) or not isinstance(doc_id, int)):
            raise ValueError("Candidate metadata requires integer chunk_id and document_id")
        if chunk_id in chunk_docs:
            raise ValueError(f"Duplicate candidate chunk ID {chunk_id}")
        chunk_docs[chunk_id] = doc_id
    seen: set[str] = set()
    for query in queries:
        query_id = query.get("id")
        if not isinstance(query_id, str) or not query_id or query_id in seen:
            raise ValueError("Query IDs must be unique non-empty strings")
        seen.add(query_id)
        if not isinstance(query.get("question"), str) or not query["question"].strip():
            raise ValueError(f"{query_id}: question is missing")
        answerable = query.get("answerable")
        labels = query.get("relevance_labels")
        if not isinstance(answerable, bool) or not isinstance(labels, list):
            raise ValueError(f"{query_id}: answerability or relevance labels malformed")
        label_ids: set[int] = set()
        for label in labels:
            if not isinstance(label, dict) or isinstance(label.get("chunk_id"), bool) or not isinstance(label.get("chunk_id"), int):
                raise ValueError(f"{query_id}: malformed relevance label")
            cid, grade = label["chunk_id"], label.get("grade")
            if cid in label_ids or cid not in chunk_docs:
                raise ValueError(f"{query_id}: duplicate or unknown labeled chunk {cid}")
            if query.get("document_filter") is not None and chunk_docs[cid] != query["document_filter"]:
                raise ValueError(f"{query_id}: labeled chunk {cid} violates document filter")
            if (isinstance(grade, bool) or not isinstance(grade, (int, float))
                    or not math.isfinite(grade) or grade < 0):
                raise ValueError(f"{query_id}: invalid relevance grade")
            label_ids.add(cid)
        if answerable != any(label["grade"] > 0 for label in labels):
            raise ValueError(f"{query_id}: answerability conflicts with relevance labels")
        doc_filter = query.get("document_filter")
        for field in ("vector_candidates", "fts_candidates", "hybrid_candidates"):
            ids = _ranking_ids(query.get(field), query_id, field)
            for cid in ids:
                if cid not in chunk_docs:
                    raise ValueError(f"{query_id}: candidate chunk {cid} has no metadata")
                if doc_filter is not None and chunk_docs[cid] != doc_filter:
                    raise ValueError(f"{query_id}: candidate chunk {cid} violates document filter")
        vector_ids = _ranking_ids(query["vector_candidates"], query_id, "vector_candidates")
        lexical_ids = _ranking_ids(query["fts_candidates"], query_id, "fts_candidates")
        hybrid_ids = _ranking_ids(query["hybrid_candidates"], query_id, "hybrid_candidates")
        if query.get("candidate_chunk_ids_in_order") != hybrid_ids:
            raise ValueError(f"{query_id}: candidate_chunk_ids_in_order differs from hybrid ranking")
        if set(label_ids) - (set(vector_ids) | set(lexical_ids)):
            # Labels can be relevant beyond retrieval; preserve them and let recall record misses.
            pass


def evaluate_artifact(data: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    validate_baseline(data)
    per_query: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for query in data["queries"]:
        labels = {item["chunk_id"]: item["grade"] for item in query["relevance_labels"]}
        vector = _ranking_ids(query["vector_candidates"], query["id"], "vector_candidates")
        lexical = _ranking_ids(query["fts_candidates"], query["id"], "fts_candidates")
        hybrid_rows = query["hybrid_candidates"]
        hybrid_ids = [row["chunk_id"] for row in hybrid_rows]
        calculated = evaluate_question(
            hybrid_ids,
            labels,
            answerable=query["answerable"],
            candidate_lists=(vector, lexical) if query["answerable"] else None,
        )
        recorded = query.get("metrics", {})
        mapping = {
            "recall@3": "recall3", "recall@5": "recall5", "precision@3": None,
            "precision@5": None, "mrr": "mrr", "ndcg@5": "ndcg5",
            "candidate_recall@20": "candidate_recall20", "candidate_recall@50": "candidate_recall50",
        }
        comparisons: dict[str, Any] = {}
        current_metrics = calculated["metrics"] or {}
        for current, old in mapping.items():
            if old is None or current not in current_metrics:
                continue
            prior = recorded.get(old)
            if prior is None:
                comparisons[current] = {"recorded": None, "recalculated": current_metrics[current], "matches": None}
            else:
                delta = current_metrics[current] - float(prior)
                comparisons[current] = {
                    "recorded": prior,
                    "recalculated": current_metrics[current],
                    "delta": delta,
                    "matches": math.isclose(float(prior), current_metrics[current], rel_tol=1e-9, abs_tol=1e-9),
                }
        result = {
            "query_id": query["id"],
            "question": query["question"],
            "answerable": query["answerable"],
            "document_filter": query.get("document_filter"),
            "relevance_labels": query["relevance_labels"],
            "rankings": {
                "vector": [{"rank": row["rank"], "chunk_id": row["chunk_id"]} for row in query["vector_candidates"]],
                "fts": [{"rank": row["rank"], "chunk_id": row["chunk_id"]} for row in query["fts_candidates"]],
                "hybrid": [{"rank": row["rank"], "chunk_id": row["chunk_id"]} for row in hybrid_rows],
            },
            "metrics": calculated["metrics"],
            "recorded_baseline_comparison": comparisons,
        }
        if not query["answerable"]:
            result["unanswerable_retrieval"] = {
                "retrieved_count": calculated["retrieved_count"],
                "retrieved_any": calculated["retrieved_any"],
                "relevance_metrics": None,
            }
        per_query.append(result)
        metric_rows.append(calculated)

    answerable_rows = [row for row in metric_rows if row["answerable"]]
    unanswerable_rows = [row for row in metric_rows if not row["answerable"]]
    return {
        "evaluation_version": "offline-retrieval-evaluation-v1",
        "dataset_version": data["dataset_version"],
        "source_artifact": {
            "path": "experiments/task-3.1c/baseline-v1.1.json",
            "sha256": source_sha256,
        },
        "metric_definitions": {
            "recall_at_k": "count of positively labeled chunks in top K divided by all positively labeled chunks",
            "precision_at_k": "count of positively labeled chunks in top K divided by K; missing result slots count as misses",
            "mrr": "reciprocal rank of the first positively labeled chunk; zero when none is retrieved",
            "ndcg": "gain = 2^grade - 1; discount = log2(rank + 1), with one-based ranks; normalized by ideal graded order",
            "candidate_recall": "recall over the union of saved vector and FTS candidate IDs, each truncated at K; candidate lists are the saved artifact lists",
            "aggregation": "unweighted macro average over answerable questions only; unanswerable questions have no relevance metrics",
        },
        "macro_average_answerable": macro_average(answerable_rows),
        "unanswerable_summary": {
            "question_count": len(unanswerable_rows),
            "retrieved_any_count": sum(bool(row["retrieved_any"]) for row in unanswerable_rows),
            "retrieved_any_rate": sum(bool(row["retrieved_any"]) for row in unanswerable_rows) / len(unanswerable_rows) if unanswerable_rows else None,
            "mean_retrieved_count": sum(row["retrieved_count"] for row in unanswerable_rows) / len(unanswerable_rows) if unanswerable_rows else None,
            "interpretation": "retrieval presence only; no relevance or answerability judgment is inferred",
        },
        "candidate_recall_limitation": "Saved vector/FTS lists contain at most five results per query. Values at K=20 and K=50 are calculated over the available saved lists; this artifact does not independently establish deeper retriever candidate-pool coverage.",
        "limitations": [
            "The benchmark has 11 questions (9 answerable, 2 unanswerable) and a small candidate corpus.",
            "Answer generation, faithfulness, citation correctness, and abstention quality are not evaluated.",
            "Candidate recall uses only candidate IDs saved in this artifact; no retrieval is rerun.",
        ],
        "questions": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source_bytes = args.source.read_bytes()
    data = json.loads(source_bytes)
    result = evaluate_artifact(data, hashlib.sha256(source_bytes).hexdigest())
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Dataset: {result['dataset_version']}; questions: {len(result['questions'])}")
    print("Answerable macro metrics:", json.dumps(result["macro_average_answerable"], sort_keys=True))
    print("Unanswerable retrieval:", json.dumps(result["unanswerable_summary"], sort_keys=True))
    matches = [entry["matches"] for q in result["questions"] for entry in q["recorded_baseline_comparison"].values() if entry["matches"] is not None]
    print(f"Recorded metric comparisons: {sum(matches)}/{len(matches)} match")
    print("Candidate recall limitation:", result["candidate_recall_limitation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
