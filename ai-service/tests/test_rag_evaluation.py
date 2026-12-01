import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR_DIR = ROOT / "experiments" / "rag-evaluation"
sys.path.insert(0, str(EVALUATOR_DIR))

from evaluate_baseline import EXPECTED_DATASET, evaluate_artifact, validate_baseline  # noqa: E402
from retrieval_metrics import (  # noqa: E402
    candidate_recall_at_k,
    evaluate_question,
    macro_average,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class RetrievalMetricTests(unittest.TestCase):
    def test_perfect_ranking(self):
        relevance = {10: 3, 20: 2}
        ranking = [10, 20, 30]
        self.assertEqual(recall_at_k(ranking, relevance, 2), 1.0)
        self.assertEqual(mean_reciprocal_rank(ranking, relevance), 1.0)
        self.assertEqual(ndcg_at_k(ranking, relevance, 2), 1.0)

    def test_relevant_item_at_lower_rank(self):
        self.assertEqual(recall_at_k([8, 9, 7], {7: 1}, 2), 0.0)
        self.assertAlmostEqual(mean_reciprocal_rank([8, 9, 7], {7: 1}), 1 / 3)

    def test_no_relevant_results_and_empty_ranking(self):
        self.assertEqual(recall_at_k([1, 2], {3: 2}, 2), 0.0)
        self.assertEqual(mean_reciprocal_rank([], {3: 2}), 0.0)
        self.assertEqual(ndcg_at_k([], {3: 2}, 5), 0.0)

    def test_multiple_relevant_chunks_with_graded_relevance(self):
        relevance = {1: 3, 2: 1, 3: 2}
        self.assertEqual(recall_at_k([2, 1], relevance, 2), 2 / 3)
        self.assertAlmostEqual(ndcg_at_k([1, 3, 2], relevance, 3), 1.0)

    def test_precision_uses_k_even_when_results_are_missing(self):
        self.assertEqual(precision_at_k([1], {1: 1}, 3), 1 / 3)

    def test_mrr_first_relevant_only(self):
        self.assertAlmostEqual(mean_reciprocal_rank([3, 2, 1], {2: 3, 1: 3}), 0.5)

    def test_ndcg_ideal_and_reversed_order(self):
        relevance = {1: 3, 2: 1}
        self.assertEqual(ndcg_at_k([1, 2], relevance, 2), 1.0)
        self.assertLess(ndcg_at_k([2, 1], relevance, 2), 1.0)

    def test_candidate_recall_uses_union(self):
        self.assertEqual(candidate_recall_at_k([1, 2], [3], {1: 3, 3: 1, 4: 2}, 2), 2 / 3)

    def test_candidate_lists_missing_or_invalid_are_rejected_by_question_evaluator(self):
        with self.assertRaises(ValueError):
            evaluate_question([1], {1: 1}, answerable=True, candidate_lists=([],))
        with self.assertRaises(ValueError):
            evaluate_question([1], {1: 1}, answerable=True, candidate_lists=(["bad"], [1]))

    def test_answerable_unanswerable_grouping_and_no_unanswerable_relevance(self):
        answerable = evaluate_question([1], {1: 2}, answerable=True)
        unanswerable = evaluate_question([2], {}, answerable=False)
        self.assertIn("metrics", answerable)
        self.assertIsNone(unanswerable["metrics"])
        with self.assertRaises(ValueError):
            evaluate_question([1], {1: 1}, answerable=False)

    def test_macro_average_is_unweighted_and_answerable_only(self):
        rows = [
            evaluate_question([1], {1: 1}, answerable=True),
            evaluate_question([2], {3: 1}, answerable=True),
            evaluate_question([4], {}, answerable=False),
        ]
        macro = macro_average(rows)
        self.assertEqual(macro["recall@3"], 0.5)
        self.assertEqual(macro["precision@3"], 1 / 6)

    def test_invalid_inputs_fail_safely(self):
        with self.assertRaises(ValueError):
            recall_at_k([1], {1: -1}, 1)
        with self.assertRaises(ValueError):
            recall_at_k([1, 1], {1: 1}, 2)
        with self.assertRaises(ValueError):
            precision_at_k([], {}, 0)


class BaselineArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "experiments" / "task-3.1c" / "baseline-v1.1.json"
        cls.data = json.loads(cls.path.read_text(encoding="utf-8"))

    def test_real_baseline_artifact_validation(self):
        validate_baseline(self.data)
        self.assertEqual(self.data["dataset_version"], EXPECTED_DATASET)
        self.assertEqual(len(self.data["queries"]), 11)
        self.assertEqual(sum(q["answerable"] for q in self.data["queries"]), 9)
        self.assertEqual(sum(not q["answerable"] for q in self.data["queries"]), 2)
        self.assertEqual(
            {chunk["chunk_id"] for chunk in self.data["candidate_chunks"]},
            {1, 2, 3, 4, 5, 12},
        )

    def test_baseline_recalculation_matches_recorded_answerable_metrics(self):
        result = evaluate_artifact(self.data, "test-hash")
        self.assertEqual(result["dataset_version"], EXPECTED_DATASET)
        self.assertEqual(len(result["questions"]), 11)
        self.assertTrue(all(
            field["matches"] is True
            for q in result["questions"]
            for field in q["recorded_baseline_comparison"].values()
            if field["matches"] is not None
        ))
        self.assertNotIn("content", json.dumps(result).lower())

    def test_baseline_validation_rejects_missing_candidate_metadata(self):
        bad = json.loads(json.dumps(self.data))
        bad["candidate_chunks"] = []
        with self.assertRaises(ValueError):
            validate_baseline(bad)

    def test_baseline_validation_rejects_missing_ranking_lists(self):
        bad = json.loads(json.dumps(self.data))
        del bad["queries"][0]["vector_candidates"]
        with self.assertRaises(ValueError):
            validate_baseline(bad)


if __name__ == "__main__":
    unittest.main()
