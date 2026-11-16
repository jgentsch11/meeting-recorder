"""File logger. All diagnostics go here; nothing is printed to the user."""

import logging
import logging.handlers
import sys

from app import config


def setup_logging() -> logging.Logger:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [handler]

    def excepthook(exc_type, exc, tb):
        logging.getLogger("app").critical(
            "uncaught exception", exc_info=(exc_type, exc, tb)
        )

    sys.excepthook = excepthook
    return logging.getLogger("app")
