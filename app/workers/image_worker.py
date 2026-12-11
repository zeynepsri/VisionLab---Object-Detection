"""Background workers for single-image detection and model (pre)loading."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import pyqtSignal

from app.workers.base import BaseWorker
from core.detection_manager import DetectionManager
from core.detector import available_devices
from core.image_processor import draw_detections


class ImageDetectionWorker(BaseWorker):
    """Loads the model if needed, runs detection and draws the result."""

    finishedOk = pyqtSignal(object, object)  # DetectionResult, annotated BGR image

    def __init__(self, manager: DetectionManager, image: np.ndarray, confidence: float, iou: float,
                 parent=None):
        super().__init__(parent)
        self.manager = manager
        self.image = image
        self.confidence = confidence
        self.iou = iou

    def run(self) -> None:
        try:
            if self.manager.detector is None or not self.manager.detector.is_loaded:
                self.status.emit("Loading model…")
            detector = self.manager.get_detector()
            self.status.emit("Detecting objects…")
            result = detector.detect(self.image, self.confidence, self.iou)
            annotated = draw_detections(self.image, result.detections, **self.manager.draw_options())
            self.finishedOk.emit(result, annotated)
        except BaseException as exc:  # noqa: BLE001 - every failure must reach the user
            self.report(exc)


class ModelLoaderWorker(BaseWorker):
    """Loads (and if necessary downloads) the configured model in the background."""

    loaded = pyqtSignal(object)  # ObjectDetector
    devicesFound = pyqtSignal(list)  # [(device_id, label)]

    def __init__(self, manager: DetectionManager, parent=None):
        super().__init__(parent)
        self.manager = manager

    def run(self) -> None:
        try:
            self.loaded.emit(self.manager.get_detector())
        except BaseException as exc:  # noqa: BLE001
            self.report(exc)
        finally:
            # Probing devices imports PyTorch, which is slow: do it here, off the GUI thread.
            self.devicesFound.emit(available_devices())
