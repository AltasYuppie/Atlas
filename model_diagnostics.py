"""Diagnostic logs for local model requests. No user prompts or responses."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger("atlas.models")
logger.addHandler(logging.NullHandler())


def configure_logging(path):
    if any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        return
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
