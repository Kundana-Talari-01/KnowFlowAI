import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError

from app.services.retrieval_service import search_full_text_chunks


class FullTextRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.chunk = SimpleNamespace(
            id=21,
            document_id=6,
            content="KnowFlow support is available on weekdays.",
            chunk_index=2,
            page_number=3,
        )

    def _statement(self):
        return self.db.execute.call_args.args[0]

    def _rows(self, rows):
        self.db.execute.return_value.all.return_value = rows

    def test_empty_queries_rejected_without_database_or_embedding_calls(self):
        for query in ("", "  ", "\t\n"):
            with self.subTest(query=repr(query)):
                with patch(
                    "app.services.retrieval_service.generate_embedding"
                ) as embedding:
                    with self.assertRaisesRegex(
                        ValueError, "Search query cannot be empty"
                    ):
                        search_full_text_chunks(self.db, query)
                embedding.assert_not_called()
        self.db.execute.assert_not_called()

    def test_top_k_validation_matches_vector_search_bounds(self):
        for top_k in (0, -1, 21):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(
                    ValueError, "top_k must be between 1 and 20"
                ):
                    search_full_text_chunks(self.db, "support", top_k=top_k)
        self.db.execute.assert_not_called()

    def test_uses_index_compatible_english_fts_and_rank_expression(self):
        self._rows([(
            self.chunk.id,
            self.chunk.document_id,
            self.chunk.content,
            self.chunk.chunk_index,
            self.chunk.page_number,
            0.625,
        )])

        with patch(
            "app.services.retrieval_service.generate_embedding"
        ) as embedding:
            results = search_full_text_chunks(
                self.db, "support weekdays", top_k=7
            )

        sql = str(self._statement().compile(dialect=postgresql.dialect()))
        self.assertIn("to_tsvector('english', document_chunks.content)", sql)
        self.assertIn("websearch_to_tsquery('english',", sql)
        self.assertIn("ts_rank_cd(", sql)
        self.assertIn("@@", sql)
        self.assertIn("ORDER BY lexical_score DESC, document_chunks.id ASC", sql)
        self.assertNotIn("embedding", sql)
        self.assertEqual(self._statement()._limit_clause.value, 7)
        embedding.assert_not_called()
        self.assertEqual(
            results,
            [{
                "chunk_id": 21,
                "document_id": 6,
                "content": "KnowFlow support is available on weekdays.",
                "chunk_index": 2,
                "page_number": 3,
                "lexical_score": 0.625,
            }],
        )

    def test_document_filter_is_applied_before_limit(self):
        self._rows([])

        search_full_text_chunks(
            self.db, "support", top_k=4, document_id=6
        )

        statement = self._statement()
        sql = str(statement.compile(dialect=postgresql.dialect()))
        self.assertIn("document_chunks.document_id =", sql)
        self.assertIn(6, statement.compile(dialect=postgresql.dialect()).params.values())
        self.assertLess(sql.index("WHERE"), sql.index("LIMIT"))
        self.assertEqual(statement._limit_clause.value, 4)

    def test_without_document_filter_and_empty_results(self):
        self._rows([])

        results = search_full_text_chunks(self.db, "no match")

        sql = str(self._statement().compile(dialect=postgresql.dialect()))
        self.assertNotIn("document_chunks.document_id =", sql)
        self.assertEqual(results, [])

    def test_database_errors_propagate_and_embedding_is_not_called(self):
        self.db.execute.side_effect = SQLAlchemyError("database unavailable")

        with patch(
            "app.services.retrieval_service.generate_embedding"
        ) as embedding:
            with self.assertRaisesRegex(
                SQLAlchemyError, "database unavailable"
            ):
                search_full_text_chunks(self.db, "support")

        embedding.assert_not_called()


if __name__ == "__main__":
    unittest.main()
