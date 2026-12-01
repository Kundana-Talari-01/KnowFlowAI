import io
import json
import logging
import unittest

from app.core.logging_config import (
    CHAT_DIAGNOSTIC_LOGGER_NAME,
    configure_chat_diagnostic_logging,
)


class ChatDiagnosticLoggingTests(unittest.TestCase):
    def test_info_event_is_visible_once_after_repeated_configuration(self):
        logger = configure_chat_diagnostic_logging()
        marked_handlers = [
            handler
            for handler in logger.handlers
            if getattr(handler, "_knowflow_chat_diagnostic_handler", False)
        ]
        self.assertEqual(logger.name, CHAT_DIAGNOSTIC_LOGGER_NAME)
        self.assertTrue(logger.isEnabledFor(logging.INFO))
        self.assertEqual(len(marked_handlers), 1)

        handler = marked_handlers[0]
        original_stream = handler.stream
        captured = io.StringIO()
        handler.setStream(captured)
        try:
            configure_chat_diagnostic_logging()
            configure_chat_diagnostic_logging()
            logger.info(
                json.dumps(
                    {
                        "event": "chat.request.received",
                        "correlation_id": "a" * 32,
                        "conversation_id": 8,
                        "elapsed_ms": 0,
                        "timestamp": "2026-12-01T00:00:00+00:00",
                    },
                    separators=(",", ":"),
                )
            )
        finally:
            handler.setStream(original_stream)

        marked_handlers_after = [
            candidate
            for candidate in logger.handlers
            if getattr(candidate, "_knowflow_chat_diagnostic_handler", False)
        ]
        output_lines = captured.getvalue().splitlines()
        self.assertEqual(len(marked_handlers_after), 1)
        self.assertEqual(len(output_lines), 1)
        self.assertEqual(
            json.loads(output_lines[0])["event"],
            "chat.request.received",
        )


if __name__ == "__main__":
    unittest.main()
