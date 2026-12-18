"""Local file logging configuration. No message content is ever logged."""

from __future__ import annotations

import logging
from pathlib import Path


LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(log_file: Path) -> logging.Logger:
    """Attach a rotating-free local file handler once and return the app logger."""
    logger = logging.getLogger("typeboard")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_file, encoding="utf-8")
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logger.addHandler(handler)
        except OSError:
            # Logging must never prevent the app from launching.
            logger.addHandler(logging.NullHandler())
    return logger
