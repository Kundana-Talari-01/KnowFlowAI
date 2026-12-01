import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from app.services.retrieval_service import search_similar_chunks


class RetrievalServiceTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.query_vector = [0.25, -0.5, 0.75]
        self.near_chunk = SimpleNamespace(
            id=11,
            document_id=4,
            chunk_index=2,
            page_number=3,
            content="A nearby matching passage.",
        )
        self.far_chunk = SimpleNamespace(
            id=12,
            document_id=4,
            chunk_index=3,
            page_number=4,
            content="A less similar passage.",
        )

    def _mock_rows(self, rows):
        self.db.execute.return_value.all.return_value = rows

    def _statement(self):
        return self.db.execute.call_args.args[0]

    def test_empty_and_whitespace_queries_are_rejected_before_embedding(self):
        for query in ("", "   ", "\t\n"):
            with self.subTest(query=repr(query)):
                with patch(
                    "app.services.retrieval_service.generate_embedding"
                ) as generate_embedding:
                    with self.assertRaisesRegex(
                        ValueError, "Search query cannot be empty"
                    ):
                        search_similar_chunks(self.db, query)

                generate_embedding.assert_not_called()
        self.db.execute.assert_not_called()

    def test_invalid_top_k_values_are_rejected_before_embedding(self):
        for top_k in (-1, 0, 21):
            with self.subTest(top_k=top_k):
                with patch(
                    "app.services.retrieval_service.generate_embedding"
                ) as generate_embedding:
                    with self.assertRaisesRegex(
                        ValueError, "top_k must be between 1 and 20"
                    ):
                        search_similar_chunks(
                            self.db,
                            "test query",
                            top_k=top_k,
                        )

                generate_embedding.assert_not_called()
        self.db.execute.assert_not_called()

    def test_generates_query_embedding_and_returns_existing_result_shape(self):
        self._mock_rows(
            [
                (self.near_chunk, 0.125),
                (self.far_chunk, 0.75),
            ]
        )

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ) as generate_embedding:
            results = search_similar_chunks(
                self.db,
                "support hours",
                top_k=2,
            )

        generate_embedding.assert_called_once_with(
            "support hours",
            task_type="RETRIEVAL_QUERY",
        )
        self.assertEqual(
            results,
            [
                {
                    "chunk_id": 11,
                    "document_id": 4,
                    "chunk_index": 2,
                    "page_number": 3,
                    "content": "A nearby matching passage.",
                    "cosine_distance": 0.125,
                },
                {
                    "chunk_id": 12,
                    "document_id": 4,
                    "chunk_index": 3,
                    "page_number": 4,
                    "content": "A less similar passage.",
                    "cosine_distance": 0.75,
                },
            ],
        )

    def test_query_uses_cosine_ascending_order_and_top_k_limit(self):
        self._mock_rows([(self.near_chunk, 0.125)])

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            results = search_similar_chunks(
                self.db,
                "support hours",
                top_k=1,
            )

        statement = self._statement()
        compiled = statement.compile(dialect=postgresql.dialect())
        sql = str(compiled)

        self.assertIn("<=>", sql)
        self.assertIn("ORDER BY cosine_distance ASC", sql)
        self.assertEqual(statement._limit_clause.value, 1)
        self.assertEqual([result["chunk_id"] for result in results], [11])

    def test_maximum_top_k_twenty_is_allowed(self):
        self._mock_rows([(self.near_chunk, 0.125)])

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            search_similar_chunks(
                self.db,
                "support hours",
                top_k=20,
            )

        self.assertEqual(self._statement()._limit_clause.value, 20)

    def test_document_id_filter_is_applied_in_sql(self):
        self._mock_rows([(self.near_chunk, 0.125)])

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            search_similar_chunks(
                self.db,
                "support hours",
                top_k=5,
                document_id=4,
            )

        compiled = self._statement().compile(dialect=postgresql.dialect())
        self.assertIn("document_chunks.document_id =", str(compiled))
        self.assertIn(4, compiled.params.values())

    def test_document_id_filter_is_omitted_when_not_provided(self):
        self._mock_rows([])

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            results = search_similar_chunks(self.db, "support hours")

        compiled = self._statement().compile(dialect=postgresql.dialect())
        self.assertNotIn("document_chunks.document_id =", str(compiled))
        self.assertEqual(results, [])

    def test_empty_database_results_return_empty_list(self):
        self._mock_rows([])

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            results = search_similar_chunks(self.db, "no matching passage")

        self.assertEqual(results, [])
        self.db.execute.assert_called_once()

    def test_provider_errors_propagate_without_querying_database(self):
        provider_error = RuntimeError("embedding provider unavailable")

        with patch(
            "app.services.retrieval_service.generate_embedding",
            side_effect=provider_error,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "embedding provider unavailable"
            ):
                search_similar_chunks(self.db, "support hours")

        self.db.execute.assert_not_called()

    def test_database_errors_propagate(self):
        database_error = SQLAlchemyError("database unavailable")
        self.db.execute.side_effect = database_error

        with patch(
            "app.services.retrieval_service.generate_embedding",
            return_value=self.query_vector,
        ):
            with self.assertRaisesRegex(
                SQLAlchemyError, "database unavailable"
            ):
                search_similar_chunks(self.db, "support hours")


if __name__ == "__main__":
    unittest.main()
