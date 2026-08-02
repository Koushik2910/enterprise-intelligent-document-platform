"""
Centralized logging setup for the EIDP ML pipeline.

Every module gets its logger via get_logger(__name__) so log lines
are attributable to the exact module that emitted them -- essential
once the pipeline has several stages (preprocessing, quality gate,
feature extraction, training) that can each fail independently.
"""
from __future__ import annotations

import logging
import sys


_CONFIGURED = False


def configure_logging(level: str = "INFO", fmt: str | None = None) -> None:
    """Configure the root logger once. Safe to call multiple times."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_format = fmt or "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=log_format,
        stream=sys.stdout,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger, configuring root logging on first use."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
