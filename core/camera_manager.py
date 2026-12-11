"""Webcam discovery and safe camera access through OpenCV."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

from core.errors import CameraError
from utils.logger import get_logger

logger = get_logger("camera")

#: DirectShow opens/probes much faster than Media Foundation on Windows.
_PREFERRED_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

PRIVACY_HINT = ("Make sure the camera is connected and not used by another application"
                + (", and that camera access is allowed in Windows Settings → Privacy & security → Camera."
                   if sys.platform == "win32" else "."))


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str


def list_cameras(max_index: int = 5) -> list[CameraDevice]:
    """Probe camera indices ``0..max_index-1`` and return those that deliver frames."""
    found: list[CameraDevice] = []
    previous_level = cv2.utils.logging.getLogLevel()
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # empty indices are expected
    try:
        for index in range(max_index):
            _probe(index, found)
    finally:
        cv2.utils.logging.setLogLevel(previous_level)
    logger.info("Camera probe found %d device(s)", len(found))
    return found


def _probe(index: int, found: list[CameraDevice]) -> None:
    cap = cv2.VideoCapture(index, _PREFERRED_BACKEND)
    try:
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(CameraDevice(index, f"Camera {index}"))
    finally:
        cap.release()


def with_friendly_names(devices: list[CameraDevice], names: list[str]) -> list[CameraDevice]:
    """Replace generic "Camera N" labels with system device names when the counts line up.

    OpenCV cannot report device names; the GUI obtains them from Qt Multimedia.
    """
    if not names or len(names) != len(devices):
        return devices
    return [CameraDevice(dev.index, name) for dev, name in zip(devices, names)]


class Camera:
    """An opened webcam. Always call :meth:`release` (or use ``with``)."""

    def __init__(self, index: int, width: int = 1280, height: int = 720, warmup_attempts: int = 20):
        self.index = index
        self._cap = cv2.VideoCapture(index, _PREFERRED_BACKEND)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(index)  # let OpenCV pick another backend
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(f"Camera {index} could not be opened. {PRIVACY_HINT}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low

        # Some cameras return a few empty frames while starting up.
        for _ in range(warmup_attempts):
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size:
                break
            time.sleep(0.05)
        else:
            self.release()
            raise CameraError(f"Camera {index} opened but did not send any images. "
                              f"Access may be blocked. {PRIVACY_HINT}")
        self.width, self.height = frame.shape[1], frame.shape[0]
        self._failures = 0
        logger.info("Opened camera %d at %dx%d", index, self.width, self.height)

    def read(self, max_failures: int = 30) -> np.ndarray:
        """Read the next frame, raising :class:`CameraError` if the camera stops responding."""
        while True:
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size:
                self._failures = 0
                return frame
            self._failures += 1
            if self._failures >= max_failures:
                raise CameraError(f"Camera {self.index} stopped sending images. "
                                  "It may have been disconnected or taken over by another application.")
            time.sleep(0.02)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Released camera %d", self.index)

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
