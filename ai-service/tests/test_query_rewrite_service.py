import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2
from google.genai import errors as genai_errors

from app.core.config import Settings, settings
from app.services import query_rewrite_service as rewrite_service


class QueryRewriteServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.models.generate_content.return_value = SimpleNamespace(
            text="What are the weekday support hours?"
        )
        self.client_patch = patch.object(rewrite_service, "_client", self.client)
        self.client_patch.start()
        self.log_patch = patch.object(rewrite_service.logger, "info")
        self.log_info = self.log_patch.start()

    def tearDown(self):
        self.log_patch.stop()
        self.client_patch.stop()

    def _events(self):
        return [json.loads(call.args[0]) for call in self.log_info.call_args_list]

    def test_success_returns_rewrite_and_logs_only_safe_fields(self):
        result = rewrite_service.rewrite_query(
            "When is support available?",
            correlation_id="corr-123",
        )

        self.assertEqual(result, "What are the weekday support hours?")
        self.assertEqual(
            [event["event"] for event in self._events()],
            ["chat.query_rewrite.attempted", "chat.query_rewrite.succeeded"],
        )
        serialized = "\n".join(call.args[0] for call in self.log_info.call_args_list)
        self.assertNotIn("When is support available?", serialized)
        self.assertNotIn("weekday support hours", serialized)
        for event in self._events():
            self.assertEqual(event["correlation_id"], "corr-123")
            self.assertIsInstance(event["duration_ms"], int)
            self.assertLessEqual(
                set(event), {"event", "correlation_id", "duration_ms", "failure_category"}
            )

    def test_empty_output_falls_back_to_original(self):
        self.client.models.generate_content.return_value.text = "  "

        result = rewrite_service.rewrite_query("Original question?")

        self.assertEqual(result, "Original question?")
        failed = self._events()[-1]
        self.assertEqual(failed["event"], "chat.query_rewrite.failed")
        self.assertEqual(failed["failure_category"], "empty_output")

    def test_malformed_output_falls_back_to_original(self):
        self.client.models.generate_content.return_value.text = "Answer: 42"

        result = rewrite_service.rewrite_query("Original question?")

        self.assertEqual(result, "Original question?")
        self.assertEqual(self._events()[-1]["failure_category"], "malformed_output")

    def test_excessively_long_output_falls_back_to_original(self):
        self.client.models.generate_content.return_value.text = "x" * (
            rewrite_service.MAX_REWRITE_LENGTH + 1
        )

        result = rewrite_service.rewrite_query("Original question?")

        self.assertEqual(result, "Original question?")
        self.assertEqual(self._events()[-1]["failure_category"], "output_too_long")

    def test_changed_number_or_negation_falls_back(self):
        self.client.models.generate_content.return_value.text = (
            "Can ACME refund 30%?"
        )

        result = rewrite_service.rewrite_query("Can ACME refund 25%?")

        self.assertEqual(result, "Can ACME refund 25%?")
        self.assertEqual(
            self._events()[-1]["failure_category"], "protected_terms_changed"
        )

    def test_changed_time_constraint_falls_back(self):
        self.client.models.generate_content.return_value.text = (
            "Can a learner request a refund within 30 days?"
        )

        result = rewrite_service.rewrite_query(
            "Can a learner request a refund before 30 days?"
        )

        self.assertEqual(
            result, "Can a learner request a refund before 30 days?"
        )
        self.assertEqual(
            self._events()[-1]["failure_category"], "protected_terms_changed"
        )

        self.client.models.generate_content.return_value.text = (
            "Can ACME refund 25%?"
        )
        result = rewrite_service.rewrite_query("Can ACME not refund 25%?")
        self.assertEqual(result, "Can ACME not refund 25%?")
        self.assertEqual(
            self._events()[-1]["failure_category"], "protected_terms_changed"
        )

    def test_new_entity_or_number_not_in_question_or_history_is_rejected(self):
        self.client.models.generate_content.return_value.text = (
            "What is the refund policy at Globex?"
        )

        result = rewrite_service.rewrite_query("What is the refund policy?")

        self.assertEqual(result, "What is the refund policy?")
        self.assertEqual(
            self._events()[-1]["failure_category"], "unsupported_entity_or_number"
        )

    def test_unexpected_local_error_falls_back_without_logging_exception_text(self):
        self.client.models.generate_content.side_effect = RuntimeError(
            "local detail that must not be logged"
        )

        result = rewrite_service.rewrite_query(
            "Original question?", correlation_id="corr-provider"
        )

        self.assertEqual(result, "Original question?")
        failed = self._events()[-1]
        self.assertEqual(failed["failure_category"], "unexpected_local_error")
        self.assertEqual(failed["exception_class"], "RuntimeError")
        self.assertNotIn(
            "local detail", "\n".join(call.args[0] for call in self.log_info.call_args_list)
        )

    def test_client_error_logs_only_safe_status_and_invalid_field_names(self):
        error = genai_errors.ClientError(
            400,
            {
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "question content must never be logged",
                    "details": [
                        {
                            "fieldViolations": [
                                {
                                    "field": "generationConfig.temperature",
                                    "description": "prompt payload must never be logged",
                                },
                                {
                                    "field": "candidate answer contains secret",
                                    "description": "question text must never be logged",
                                },
                            ]
                        }
                    ],
                }
            },
        )
        self.client.models.generate_content.side_effect = error

        result = rewrite_service.rewrite_query(
            "Original question?", correlation_id="corr-client-error"
        )

        self.assertEqual(result, "Original question?")
        record = self._events()[-1]
        self.assertEqual(record["failure_category"], "provider_client_error")
        self.assertEqual(record["exception_class"], "ClientError")
        self.assertEqual(record["provider_code"], 400)
        self.assertEqual(record["provider_status"], "INVALID_ARGUMENT")
        self.assertEqual(
            record["invalid_argument_fields"], ["generationConfig.temperature"]
        )
        output = "\n".join(call.args[0] for call in self.log_info.call_args_list)
        self.assertNotIn("question content", output)
        self.assertNotIn("prompt payload", output)
        self.assertNotIn("candidate answer", output)

    def test_server_error_is_distinct_and_records_safe_provider_fields(self):
        self.client.models.generate_content.side_effect = genai_errors.ServerError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "secret"}},
        )

        result = rewrite_service.rewrite_query("Original question?")

        self.assertEqual(result, "Original question?")
        record = self._events()[-1]
        self.assertEqual(record["failure_category"], "provider_server_error")
        self.assertEqual(record["exception_class"], "ServerError")
        self.assertEqual(record["provider_code"], 503)
        self.assertEqual(record["provider_status"], "UNAVAILABLE")
        self.assertNotIn("secret", "\n".join(call.args[0] for call in self.log_info.call_args_list))

    def test_transport_error_is_distinct(self):
        self.client.models.generate_content.side_effect = httpx2.TransportError(
            "transport details"
        )

        result = rewrite_service.rewrite_query("Original question?")

        self.assertEqual(result, "Original question?")
        record = self._events()[-1]
        self.assertEqual(record["failure_category"], "transport_error")
        self.assertEqual(record["exception_class"], "TransportError")
        self.assertNotIn("transport details", "\n".join(call.args[0] for call in self.log_info.call_args_list))

    def test_timeout_falls_back_and_client_uses_single_bounded_attempt(self):
        self.client.models.generate_content.side_effect = httpx2.TimeoutException(
            "timed out"
        )

        result = rewrite_service.rewrite_query(
            "Original question?", correlation_id="corr-timeout"
        )

        self.assertEqual(result, "Original question?")
        self.assertEqual(self._events()[-1]["failure_category"], "timeout")
        self.assertEqual(self._events()[-1]["exception_class"], "TimeoutException")

    def test_follow_up_prompt_uses_prior_user_turns_not_assistant_claims(self):
        history = [
            {"role": "user", "content": "How does the refund process work?"},
            {"role": "assistant", "content": "The refund takes five days."},
        ]

        result = rewrite_service.rewrite_query(
            "What about timing?", conversation_history=history
        )

        self.assertEqual(result, "What are the weekday support hours?")
        prompt = self.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("How does the refund process work?", prompt)
        self.assertNotIn("The refund takes five days.", prompt)

    def test_rewrite_client_configuration_is_dedicated_and_retry_free(self):
        fake_client = object()
        with patch.object(rewrite_service.genai, "Client", return_value=fake_client) as make_client:
            result = rewrite_service._build_client(4_000)

        self.assertIs(result, fake_client)
        options = make_client.call_args.kwargs["http_options"]
        self.assertEqual(options.timeout, 4_000)
        self.assertEqual(options.retry_options.attempts, 1)

    def test_configuration_defaults_to_disabled_with_short_timeout(self):
        self.assertFalse(
            Settings.model_fields["QUERY_REWRITING_ENABLED"].default
        )
        self.assertEqual(
            Settings.model_fields["QUERY_REWRITE_TIMEOUT_MS"].default,
            5_000,
        )
        self.assertEqual(settings.QUERY_REWRITE_TIMEOUT_MS, 5_000)


if __name__ == "__main__":
    unittest.main()
