import unittest
from unittest.mock import Mock, patch

from app.services.retrieval_service import search_hybrid_chunks


def chunk(chunk_id, **extra):
    return {
        "chunk_id": chunk_id,
        "document_id": 8,
        "content": f"chunk {chunk_id}",
        "chunk_index": chunk_id,
        "page_number": chunk_id,
        **extra,
    }


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()

    def _search(self, vector, lexical, *, top_k=3, document_id=8):
        vector_patch = patch(
            "app.services.retrieval_service.search_similar_chunks",
            return_value=vector,
        )
        lexical_patch = patch(
            "app.services.retrieval_service.search_full_text_chunks",
            return_value=lexical,
        )
        vector_mock = vector_patch.start()
        lexical_mock = lexical_patch.start()
        self.addCleanup(vector_patch.stop)
        self.addCleanup(lexical_patch.stop)
        result = search_hybrid_chunks(
            self.db, "test query", top_k=top_k, document_id=document_id
        )
        return result, vector_mock, lexical_mock

    def test_rrf_scores_merge_duplicate_and_equal_rank_contributions(self):
        vector = [
            chunk(1, cosine_distance=0.1),
            chunk(2, cosine_distance=0.2),
        ]
        lexical = [
            chunk(2, lexical_score=0.8),
            chunk(1, lexical_score=0.4),
        ]

        results, _, _ = self._search(vector, lexical, top_k=2)

        by_id = {result["chunk_id"]: result for result in results}
        self.assertEqual(by_id[1]["vector_rank"], 1)
        self.assertEqual(by_id[1]["lexical_rank"], 2)
        self.assertAlmostEqual(by_id[1]["rrf_score"], 1 / 61 + 1 / 62)
        self.assertEqual(by_id[2]["vector_rank"], 2)
        self.assertEqual(by_id[2]["lexical_rank"], 1)
        self.assertAlmostEqual(by_id[2]["rrf_score"], 1 / 62 + 1 / 61)
        self.assertIn("cosine_distance", by_id[1])
        self.assertIn("lexical_score", by_id[1])

    def test_single_list_results_get_one_contribution_and_null_other_rank(self):
        results, _, _ = self._search(
            [chunk(3)], [chunk(4, lexical_score=0.3)], top_k=2
        )

        by_id = {result["chunk_id"]: result for result in results}
        self.assertAlmostEqual(by_id[3]["rrf_score"], 1 / 61)
        self.assertEqual(by_id[3]["vector_rank"], 1)
        self.assertIsNone(by_id[3]["lexical_rank"])
        self.assertAlmostEqual(by_id[4]["rrf_score"], 1 / 61)
        self.assertIsNone(by_id[4]["vector_rank"])
        self.assertEqual(by_id[4]["lexical_rank"], 1)

    def test_empty_retriever_results_are_handled(self):
        for vector, lexical in (([], [chunk(4)]), ([chunk(3)], []), ([], [])):
            with self.subTest(vector=bool(vector), lexical=bool(lexical)):
                results, _, _ = self._search(vector, lexical)
                self.assertEqual(len(results), len(vector) + len(lexical))

    def test_sorting_is_deterministic_by_score_best_rank_then_chunk_id(self):
        # Symmetric ranks produce equal RRF scores and best ranks; chunk ID
        # provides the final deterministic tie-break.
        results, _, _ = self._search(
            [chunk(9), chunk(2)], [chunk(2), chunk(9)], top_k=2
        )
        self.assertEqual([result["chunk_id"] for result in results], [2, 9])

    def test_candidate_pool_formula_and_arguments_for_both_retrievers(self):
        for top_k, expected in ((1, 20), (5, 20), (6, 24), (20, 80)):
            with self.subTest(top_k=top_k):
                _, vector_mock, lexical_mock = self._search(
                    [], [], top_k=top_k
                )
                expected_call = {
                    "top_k": expected,
                    "document_id": 8,
                    "_allow_candidate_pool": True,
                }
                vector_mock.assert_called_once_with(
                    self.db, "test query", **expected_call
                )
                lexical_mock.assert_called_once_with(
                    self.db, "test query", **expected_call
                )

    def test_validation_precedes_retriever_calls(self):
        with patch(
            "app.services.retrieval_service.search_similar_chunks"
        ) as vector, patch(
            "app.services.retrieval_service.search_full_text_chunks"
        ) as lexical:
            for query, top_k in (("", 3), ("  ", 3), ("valid", 0), ("valid", 21)):
                with self.subTest(query=query, top_k=top_k):
                    with self.assertRaises(ValueError):
                        search_hybrid_chunks(self.db, query, top_k=top_k)
            vector.assert_not_called()
            lexical.assert_not_called()

    def test_retriever_errors_propagate(self):
        with patch(
            "app.services.retrieval_service.search_similar_chunks",
            side_effect=RuntimeError("vector failed"),
        ), patch(
            "app.services.retrieval_service.search_full_text_chunks"
        ) as lexical:
            with self.assertRaisesRegex(RuntimeError, "vector failed"):
                search_hybrid_chunks(self.db, "query")
            lexical.assert_not_called()

        with patch(
            "app.services.retrieval_service.search_similar_chunks",
            return_value=[],
        ), patch(
            "app.services.retrieval_service.search_full_text_chunks",
            side_effect=RuntimeError("lexical failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "lexical failed"):
                search_hybrid_chunks(self.db, "query")


if __name__ == "__main__":
    unittest.main()
