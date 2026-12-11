"""Shared worker utilities.

:class:`FrameBuffer` implements a "latest frame wins" hand-off between a worker
thread and the GUI: the worker never queues more than one pending frame, so a slow
GUI can never cause frames to pile up in memory.
"""

from __future__ import annotations

import threading

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core.errors import to_user_error
from utils.logger import get_logger

logger = get_logger("workers")


class FrameBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None

    def put(self, frame: np.ndarray) -> bool:
        """Store ``frame``; returns True if the GUI needs to be notified."""
        with self._lock:
            was_empty = self._frame is None
            self._frame = frame
            return was_empty

    def take(self) -> np.ndarray | None:
        with self._lock:
            frame, self._frame = self._frame, None
            return frame


class BaseWorker(QThread):
    """QThread with cooperative stop/pause and uniform error reporting."""

    failed = pyqtSignal(str, str)  # title, message
    status = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()

    def stop(self) -> None:
        self._stop.set()
        self._resume.set()  # wake a paused worker so it can exit

    def pause(self) -> None:
        self._resume.clear()

    def resume(self) -> None:
        self._resume.set()

    @property
    def paused(self) -> bool:
        return not self._resume.is_set()

    def stop_requested(self) -> bool:
        """Blocks while paused; returns True when the worker should exit."""
        while not self._resume.wait(0.1):
            if self._stop.is_set():
                break
        return self._stop.is_set()

    def report(self, exc: BaseException) -> None:
        logger.exception("%s failed", type(self).__name__, exc_info=exc)
        self.failed.emit(*to_user_error(exc))
