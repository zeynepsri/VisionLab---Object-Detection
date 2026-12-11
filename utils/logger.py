"""Logging setup: a rotating log file for technical details plus console warnings."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured_file: Path | None = None


def setup_logging(log_dir: Path, level: int = logging.INFO) -> Path:
    """Configure the ``visionlab`` logger once and return the log file path."""
    global _configured_file
    if _configured_file is not None:
        return _configured_file

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "visionlab.log"

    root = logging.getLogger("visionlab")
    root.setLevel(level)
    root.propagate = False

    file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(name)s: %(message)s"))
    root.addHandler(console)

    _configured_file = log_file
    return log_file


def get_logger(name: str) -> logging.Logger:
    """Return a child of the application logger, e.g. ``get_logger("detector")``."""
    return logging.getLogger(f"visionlab.{name}")


def log_file_path() -> Path | None:
    return _configured_file
