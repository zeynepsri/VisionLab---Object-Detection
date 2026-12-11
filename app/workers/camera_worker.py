"""Background workers for webcam discovery and live detection."""

from __future__ import annotations

import threading
import time

from PyQt6.QtCore import pyqtSignal

from app.workers.base import BaseWorker, FrameBuffer
from core.camera_manager import Camera, list_cameras
from core.detection_manager import DetectionAccumulator, DetectionManager
from core.image_processor import draw_detections
from core.video_processor import FPSCounter


class CameraProbeWorker(BaseWorker):
    """Lists available cameras without blocking the GUI (opening cameras can be slow)."""

    found = pyqtSignal(list)  # list[CameraDevice]

    def run(self) -> None:
        try:
            self.found.emit(list_cameras())
        except BaseException as exc:  # noqa: BLE001
            self.report(exc)
            self.found.emit([])


class CameraWorker(BaseWorker):
    """Captures frames, runs detection and publishes annotated frames + live stats."""

    frameAvailable = pyqtSignal()
    started_ok = pyqtSignal(int, int)  # width, height
    stats = pyqtSignal(dict)
    finishedOk = pyqtSignal(object)  # dict summary

    STATS_INTERVAL_S = 0.25

    def __init__(self, manager: DetectionManager, camera_index: int, confidence: float, iou: float,
                 parent=None):
        super().__init__(parent)
        self.manager = manager
        self.camera_index = camera_index
        self.frames = FrameBuffer()
        self._params_lock = threading.Lock()
        self._params = (confidence, iou)
        self.accumulator = DetectionAccumulator()

    def set_params(self, confidence: float, iou: float) -> None:
        with self._params_lock:
            self._params = (confidence, iou)

    def run(self) -> None:
        camera: Camera | None = None
        start = time.perf_counter()
        try:
            self.status.emit("Loading model…")
            detector = self.manager.get_detector()
            if self._stop.is_set():
                return
            self.status.emit("Starting camera…")
            camera = Camera(self.camera_index)
            self.started_ok.emit(camera.width, camera.height)
            start = time.perf_counter()
            fps = FPSCounter()
            last_stats = 0.0
            draw = self.manager.draw_options()
            while not self.stop_requested():
                frame = camera.read()
                with self._params_lock:
                    confidence, iou = self._params
                result = detector.detect(frame, confidence, iou)
                annotated = draw_detections(frame, result.detections, **draw)
                self.accumulator.update(result)
                current_fps = fps.tick()
                if self.frames.put(annotated):
                    self.frameAvailable.emit()
                now = time.perf_counter()
                if now - last_stats >= self.STATS_INTERVAL_S:
                    last_stats = now
                    self.stats.emit({
                        "fps": current_fps, "objects": result.total, "counts": result.counts_by_class,
                        "class_ids": result.class_ids, "inference_ms": result.inference_ms,
                        "elapsed_s": now - start, "frames": self.accumulator.frames,
                    })
        except BaseException as exc:  # noqa: BLE001
            self.report(exc)
        finally:
            if camera is not None:
                camera.release()
            self.finishedOk.emit({"camera_index": self.camera_index, "duration_s": time.perf_counter() - start,
                                  "stats": self.accumulator})
