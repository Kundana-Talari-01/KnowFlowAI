import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.api.routes import chat as chat_route
from app.db.session import get_db
from app.main import app
from app.services.answer_service import GeminiGenerationError


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.conversation = SimpleNamespace(
            id=42,
            title="New conversation",
            updated_at=None,
        )
        self.db = Mock()
        self._configure_db(previous_messages=[], is_first_message=True)

        def override_get_db():
            yield self.db

        app.dependency_overrides[get_db] = override_get_db

    def tearDown(self):
        app.dependency_overrides.pop(get_db, None)

    def _configure_db(self, previous_messages, is_first_message):
        self.db.get.return_value = self.conversation
        first_query = Mock()
        first_query.filter.return_value.first.return_value = (
            None if is_first_message else previous_messages[0]
        )
        history_query = Mock()
        history_query.filter.return_value.order_by.return_value.all.return_value = previous_messages
        self.db.query.side_effect = [first_query, history_query]
        refresh_ids = iter((101, 102))

        def refresh(message):
            message.id = next(refresh_ids)

        self.db.refresh.side_effect = refresh

    @staticmethod
    def _hybrid_chunk():
        return {
            "chunk_id": 17,
            "document_id": 9,
            "page_number": 4,
            "content": "Learner support is available on weekdays.",
            "chunk_index": 2,
            "vector_rank": 1,
            "lexical_rank": 2,
            "rrf_score": 0.032,
            "cosine_distance": 0.12,
            "lexical_score": 0.4,
        }

    def test_chat_uses_hybrid_results_and_preserves_response_and_sources(self):
        chunks = [self._hybrid_chunk()]
        answer = "Support is available on weekdays. [Chunk ID: 17]"
        sources = [{"chunk_id": 17, "document_id": 9, "page_number": 4}]

        with patch(
            "app.api.routes.chat.search_hybrid_chunks",
            return_value=chunks,
        ) as hybrid_search, patch(
            "app.api.routes.chat.generate_grounded_answer",
            return_value={"answer": answer, "sources": sources},
        ) as generate_answer, patch(
            "app.api.routes.chat.generate_conversation_title",
            return_value="Learner support",
        ) as generate_title, patch(
            "app.api.routes.chat.logger.info"
        ) as log_info:
            response = self.client.post(
                "/api/v1/chat",
                json={
                    "conversation_id": 42,
                    "question": "When is support available?",
                    "document_id": 9,
                    "top_k": 7,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(hasattr(chat_route, "search_similar_chunks"))
        self.assertEqual(
            response.json(),
            {
                "conversation_id": 42,
                "user_message_id": 101,
                "assistant_message_id": 102,
                "answer": answer,
                "sources": sources,
            },
        )
        self.assertEqual(
            set(response.json()),
            {
                "conversation_id",
                "user_message_id",
                "assistant_message_id",
                "answer",
                "sources",
            },
        )
        hybrid_search.assert_called_once_with(
            db=self.db,
            query="When is support available?",
            top_k=7,
            document_id=9,
        )
        generate_answer.assert_called_once_with(
            question="When is support available?",
            retrieved_chunks=chunks,
            conversation_history=[],
        )
        generate_title.assert_called_once_with("When is support available?")
        saved_messages = [
            call.args[0]
            for call in self.db.add.call_args_list
            if hasattr(call.args[0], "role")
        ]
        self.assertEqual(
            [(message.role, message.content) for message in saved_messages],
            [
                ("user", "When is support available?"),
                ("assistant", answer),
            ],
        )
        self.db.commit.assert_called_once()

        log_records = [json.loads(call.args[0]) for call in log_info.call_args_list]
        event_names = [record["event"] for record in log_records]
        self.assertEqual(
            event_names,
            [
                "chat.request.received",
                "chat.conversation.loaded",
                "chat.conversation_history.loaded",
                "chat.user_message.flushed",
                "chat.hybrid_retrieval.started",
                "chat.hybrid_retrieval.completed",
                "chat.answer_generation.started",
                "chat.answer_generation.completed",
                "chat.title_generation.started",
                "chat.title_generation.completed",
                "chat.database_commit.started",
                "chat.database_commit.completed",
                "chat.request.completed",
            ],
        )
        correlation_ids = {record["correlation_id"] for record in log_records}
        self.assertEqual(len(correlation_ids), 1)
        self.assertRegex(next(iter(correlation_ids)), r"^[0-9a-f]{32}$")
        for record in log_records:
            self.assertEqual(record["conversation_id"], 42)
            self.assertTrue(record["timestamp"].endswith("+00:00"))
            self.assertIsInstance(record["elapsed_ms"], int)
        completed_stages = {
            "chat.conversation.loaded",
            "chat.conversation_history.loaded",
            "chat.user_message.flushed",
            "chat.hybrid_retrieval.completed",
            "chat.answer_generation.completed",
            "chat.title_generation.completed",
            "chat.database_commit.completed",
        }
        for record in log_records:
            if record["event"] in completed_stages:
                self.assertIsInstance(record["stage_elapsed_ms"], int)
        serialized_logs = "\n".join(
            call.args[0] for call in log_info.call_args_list
        )
        self.assertNotIn("When is support available?", serialized_logs)
        self.assertNotIn("Learner support is available on weekdays.", serialized_logs)
        self.assertNotIn("rrf_score", serialized_logs)

    def test_follow_up_history_is_preserved_and_title_is_not_regenerated(self):
        self.conversation.title = "Existing title"
        previous = [
            SimpleNamespace(role="user", content="Tell me about support."),
            SimpleNamespace(role="assistant", content="It is available weekdays."),
        ]
        self._configure_db(previous, is_first_message=False)

        with patch(
            "app.api.routes.chat.search_hybrid_chunks", return_value=[]
        ), patch(
            "app.api.routes.chat.generate_grounded_answer",
            return_value={"answer": "Fallback", "sources": []},
        ) as generate_answer, patch(
            "app.api.routes.chat.generate_conversation_title"
        ) as generate_title:
            response = self.client.post(
                "/api/v1/chat",
                json={"conversation_id": 42, "question": "What hours?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            generate_answer.call_args.kwargs["conversation_history"],
            [
                {"role": "user", "content": "Tell me about support."},
                {"role": "assistant", "content": "It is available weekdays."},
            ],
        )
        generate_title.assert_not_called()
        self.db.commit.assert_called_once()

    def test_query_rewrite_runs_in_shadow_without_changing_original_question(self):
        original_question = "What about support hours?"
        rewritten_query = "When is learner support available?"
        chunks = [self._hybrid_chunk()]
        self._configure_db(previous_messages=[], is_first_message=True)

        with patch.object(chat_route.settings, "QUERY_REWRITING_ENABLED", True), patch(
            "app.api.routes.chat.rewrite_query",
            return_value=rewritten_query,
        ) as rewrite, patch(
            "app.api.routes.chat.search_hybrid_chunks",
            return_value=chunks,
        ) as hybrid_search, patch(
            "app.api.routes.chat.generate_grounded_answer",
            return_value={"answer": "Grounded answer.", "sources": []},
        ) as generate_answer, patch(
            "app.api.routes.chat.generate_conversation_title",
            return_value="Original title",
        ) as generate_title, patch(
            "app.api.routes.chat.logger.info"
        ) as log_info:
            response = self.client.post(
                "/api/v1/chat",
                json={"conversation_id": 42, "question": original_question},
            )

        self.assertEqual(response.status_code, 200)
        rewrite.assert_called_once_with(
            question=original_question,
            conversation_history=[],
            correlation_id=unittest.mock.ANY,
        )
        hybrid_search.assert_called_once_with(
            db=self.db,
            query=original_question,
            top_k=3,
            document_id=None,
        )
        generate_answer.assert_called_once_with(
            question=original_question,
            retrieved_chunks=chunks,
            conversation_history=[],
        )
        generate_title.assert_called_once_with(original_question)
        saved_user_messages = [
            call.args[0].content
            for call in self.db.add.call_args_list
            if getattr(call.args[0], "role", None) == "user"
        ]
        self.assertEqual(saved_user_messages, [original_question])
        self.assertEqual(hybrid_search.call_count, 1)
        logged = "\n".join(call.args[0] for call in log_info.call_args_list)
        self.assertNotIn(original_question, logged)
        self.assertNotIn(rewritten_query, logged)

    def test_query_rewriting_disabled_by_default_and_not_invoked(self):
        with patch.object(chat_route.settings, "QUERY_REWRITING_ENABLED", False), patch(
            "app.api.routes.chat.rewrite_query"
        ) as rewrite, patch(
            "app.api.routes.chat.search_hybrid_chunks", return_value=[]
        ) as hybrid_search, patch(
            "app.api.routes.chat.generate_conversation_title", return_value="A title"
        ):
            response = self.client.post(
                "/api/v1/chat",
                json={"conversation_id": 42, "question": "Original question?"},
            )

        self.assertEqual(response.status_code, 200)
        rewrite.assert_not_called()
        self.assertEqual(hybrid_search.call_args.kwargs["query"], "Original question?")

    def test_empty_hybrid_results_keep_fallback_and_empty_sources(self):
        with patch(
            "app.api.routes.chat.search_hybrid_chunks", return_value=[]
        ) as hybrid_search, patch(
            "app.api.routes.chat.generate_conversation_title",
            return_value="Unknown answer",
        ):
            response = self.client.post(
                "/api/v1/chat",
                json={"conversation_id": 42, "question": "An unsupported question?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["answer"],
            "I couldn't find relevant information in the uploaded documents.",
        )
        self.assertEqual(response.json()["sources"], [])
        hybrid_search.assert_called_once()
        self.db.commit.assert_called_once()

    def test_gemini_answer_failure_stays_safe_and_rolls_back(self):
        provider_error = GeminiGenerationError(503, "UNAVAILABLE")
        with patch(
            "app.api.routes.chat.search_hybrid_chunks",
            return_value=[self._hybrid_chunk()],
        ), patch(
            "app.api.routes.chat.generate_grounded_answer",
            side_effect=provider_error,
        ), patch(
            "app.api.routes.chat.generate_conversation_title"
        ) as generate_title, patch(
            "app.api.routes.chat.logger.info"
        ) as log_info:
            response = self.client.post(
                "/api/v1/chat",
                json={"conversation_id": 42, "question": "When is support?"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "Gemini is temporarily unavailable. Please retry shortly."},
        )
        self.db.rollback.assert_called_once()
        self.db.commit.assert_not_called()
        generate_title.assert_not_called()
        failure_records = [
            json.loads(call.args[0])
            for call in log_info.call_args_list
            if json.loads(call.args[0])["event"] == "chat.request.failed"
        ]
        self.assertEqual(len(failure_records), 1)
        failure_record = failure_records[0]
        self.assertEqual(failure_record["stage"], "answer_generation")
        self.assertEqual(failure_record["error_class"], "GeminiGenerationError")
        self.assertEqual(failure_record["provider_code"], 503)
        self.assertEqual(failure_record["provider_status"], "UNAVAILABLE")
        self.assertIsInstance(failure_record["elapsed_ms"], int)

    def test_title_generation_fallback_is_timed_and_classified(self):
        with patch(
            "app.api.routes.chat.search_hybrid_chunks",
            return_value=[self._hybrid_chunk()],
        ), patch(
            "app.api.routes.chat.generate_grounded_answer",
            return_value={"answer": "Supported answer.", "sources": []},
        ), patch(
            "app.api.routes.chat.generate_conversation_title",
            side_effect=GeminiGenerationError(503, "UNAVAILABLE"),
        ), patch(
            "app.api.routes.chat.logger.info"
        ) as log_info:
            response = self.client.post(
                "/api/v1/chat",
                json={
                    "conversation_id": 42,
                    "question": "Use this as fallback title",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.conversation.title, "Use this as fallback title")
        records = [json.loads(call.args[0]) for call in log_info.call_args_list]
        failed_title = next(
            record
            for record in records
            if record["event"] == "chat.title_generation.failed"
        )
        completed_title = next(
            record
            for record in records
            if record["event"] == "chat.title_generation.completed"
        )
        self.assertEqual(failed_title["error_class"], "GeminiGenerationError")
        self.assertEqual(failed_title["provider_code"], 503)
        self.assertEqual(failed_title["provider_status"], "UNAVAILABLE")
        self.assertEqual(completed_title["outcome"], "fallback")
        self.assertIsInstance(completed_title["stage_elapsed_ms"], int)
        self.db.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
