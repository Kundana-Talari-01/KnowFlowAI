import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.genai.errors import APIError

from app.services.answer_service import (
    GeminiGenerationError,
    generate_grounded_answer,
)


class ChatAnswerServiceTests(unittest.TestCase):
    def test_grounded_answer_preserves_history_and_sources(self):
        chunks = [
            {
                "chunk_id": 7,
                "document_id": 3,
                "page_number": 2,
                "content": "Learner support is available on weekdays.",
            }
        ]
        history = [{"role": "user", "content": "Tell me about support."}]

        with patch(
            "app.services.answer_service.client.models.generate_content",
            return_value=SimpleNamespace(text="Weekdays. [Chunk ID: 7]"),
        ) as generate:
            result = generate_grounded_answer(
                "What days?", chunks, conversation_history=history
            )

        prompt = generate.call_args.kwargs["contents"]
        self.assertIn("USER: Tell me about support.", prompt)
        self.assertIn("LATEST USER QUESTION:\nWhat days?", prompt)
        self.assertEqual(result["answer"], "Weekdays. [Chunk ID: 7]")
        self.assertEqual(
            result["sources"],
            [{"chunk_id": 7, "document_id": 3, "page_number": 2}],
        )

    def test_no_retrieved_context_keeps_existing_fallback(self):
        self.assertEqual(
            generate_grounded_answer("Question", []),
            {
                "answer": "I couldn't find relevant information in the uploaded documents.",
                "sources": [],
            },
        )

    def test_hybrid_rank_fields_are_not_added_to_prompt_or_public_sources(self):
        hybrid_chunk = {
            "chunk_id": 19,
            "document_id": 6,
            "page_number": 5,
            "content": "Support is open on weekdays.",
            "vector_rank": 1,
            "lexical_rank": 2,
            "rrf_score": 0.032,
            "cosine_distance": 0.12,
            "lexical_score": 0.4,
        }
        with patch(
            "app.services.answer_service.client.models.generate_content",
            return_value=SimpleNamespace(text="Weekdays. [Chunk ID: 19]"),
        ) as generate:
            result = generate_grounded_answer("When is support?", [hybrid_chunk])

        prompt = generate.call_args.kwargs["contents"]
        self.assertNotIn("vector_rank", prompt)
        self.assertNotIn("lexical_rank", prompt)
        self.assertNotIn("rrf_score", prompt)
        self.assertNotIn("cosine_distance", prompt)
        self.assertNotIn("lexical_score", prompt)
        self.assertEqual(
            result["sources"],
            [{"chunk_id": 19, "document_id": 6, "page_number": 5}],
        )

    def test_provider_5xx_is_classified_as_temporary_and_safe(self):
        chunk = {
            "chunk_id": 7,
            "document_id": 3,
            "page_number": 2,
            "content": "Learner support is available on weekdays.",
        }
        provider_error = APIError(
            503,
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "Temporary provider detail",
                }
            },
        )

        with patch(
            "app.services.answer_service.client.models.generate_content",
            side_effect=provider_error,
        ):
            with self.assertRaises(GeminiGenerationError) as raised:
                generate_grounded_answer("What days?", [chunk])

        self.assertEqual(raised.exception.provider_code, 503)
        self.assertEqual(raised.exception.provider_status, "UNAVAILABLE")
        self.assertEqual(raised.exception.http_status_code, 503)
        self.assertIn("temporarily unavailable", raised.exception.public_detail)
        self.assertNotIn("Temporary provider detail", raised.exception.public_detail)

    def test_provider_rate_limit_has_a_distinct_safe_response(self):
        chunk = {
            "chunk_id": 7,
            "document_id": 3,
            "page_number": 2,
            "content": "Learner support is available on weekdays.",
        }
        with patch(
            "app.services.answer_service.client.models.generate_content",
            side_effect=APIError(
                429,
                {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
            ),
        ):
            with self.assertRaises(GeminiGenerationError) as raised:
                generate_grounded_answer("What days?", [chunk])

        self.assertEqual(raised.exception.http_status_code, 429)
        self.assertIn("rate-limiting", raised.exception.public_detail)


if __name__ == "__main__":
    unittest.main()
