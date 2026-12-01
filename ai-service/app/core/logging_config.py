import logging
import sys
from typing import TextIO


CHAT_DIAGNOSTIC_LOGGER_NAME = "app.api.routes.chat"
_CHAT_HANDLER_MARKER = "_knowflow_chat_diagnostic_handler"


def configure_chat_diagnostic_logging(
    stream: TextIO | None = None,
) -> logging.Logger:
    """Send chat diagnostic JSON to stderr once, independent of Uvicorn."""
    logger = logging.getLogger(CHAT_DIAGNOSTIC_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    has_chat_handler = any(
        getattr(handler, _CHAT_HANDLER_MARKER, False)
        for handler in logger.handlers
    )
    has_output_handler = any(
        not isinstance(handler, logging.NullHandler)
        for handler in logger.handlers
    )
    if not has_chat_handler and not has_output_handler:
        handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        setattr(handler, _CHAT_HANDLER_MARKER, True)
        logger.addHandler(handler)

    return logger
