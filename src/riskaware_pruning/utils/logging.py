"""Logging setup helpers."""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure concise console logging."""
    logging.basicConfig(level=level, format='%(asctime)s | %(levelname)s | %(message)s')
