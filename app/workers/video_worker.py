"""Background workers for video detection and plain video playback (preview)."""

from __future__ import annotations

import threading
import time

from PyQt6.QtCore import pyqtSignal

from app.workers.base import BaseWorker, FrameBuffer
from core.detection_manager import DetectionManager
from core.video_processor import FrameUpdate, VideoReader, VideoSummary, process_video


class VideoDetectionWorker(BaseWorker):
    """Runs :func:`process_video` and streams annotated frames and statistics to the GUI."""

    frameAvailable = pyqtSignal()
    progress = pyqtSignal(dict)
    finishedOk = pyqtSignal(object)  # VideoSummary

    STATS_INTERVAL_S = 0.15

    def __init__(self, manager: DetectionManager, video_path: str, output_path: str,
                 confidence: float, iou: float, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.video_path = video_path
        self.output_path = output_path
        self.frames = FrameBuffer()
        self._params_lock = threading.Lock()
        self._params = (confidence, iou)
        self._last_stats = 0.0

    def set_params(self, confidence: float, iou: float) -> None:
        with self._params_lock:
            self._params = (confidence, iou)

    def _get_params(self) -> tuple[float, float]:
        with self._params_lock:
            return self._params

    def _on_frame(self, update: FrameUpdate) -> None:
        if self.frames.put(update.annotated):
            self.frameAvailable.emit()
        now = time.perf_counter()
        if now - self._last_stats >= self.STATS_INTERVAL_S or update.index == update.total:
            self._last_stats = now
            s = update.stats
            self.progress.emit({
                "frame": update.index, "total": update.total, "fps": update.fps,
                "objects": update.result.total, "total_detections": s.total_detections,
                "estimated_objects": s.estimated_objects, "peaks": s.peaks_sorted,
                "class_ids": dict(s.class_ids), "inference_ms": update.result.inference_ms,
            })

    def run(self) -> None:
        try:
            self.status.emit("Loading model…")
            detector = self.manager.get_detector()
            self.status.emit("Processing video…")
            summary: VideoSummary = process_video(
                detector, self.video_path, self.output_path,
                draw_options=self.manager.draw_options(),
                on_frame=self._on_frame, should_stop=self.stop_requested, get_params=self._get_params)
            self.finishedOk.emit(summary)
        except BaseException as exc:  # noqa: BLE001
            self.report(exc)


class VideoPlaybackWorker(BaseWorker):
    """Plays a video file at its native frame rate (no detection) for previewing."""

    frameAvailable = pyqtSignal()
    position = pyqtSignal(int, int)  # current frame, total frames
    ended = pyqtSignal()

    def __init__(self, path: str, start_frame: int = 0, parent=None):
        super().__init__(parent)
        self.path = path
        self.start_frame = start_frame
        self.frames = FrameBuffer()
        self._seek_lock = threading.Lock()
        self._seek_to: int | None = None

    def seek(self, frame_index: int) -> None:
        with self._seek_lock:
            self._seek_to = frame_index

    def run(self) -> None:
        try:
            with VideoReader(self.path) as reader:
                total = reader.info.frame_count
                interval = 1.0 / reader.info.fps
                if self.start_frame:
                    reader.seek(self.start_frame)
                index = self.start_frame
                next_time = time.perf_counter()
                while not self.stop_requested():
                    with self._seek_lock:
                        seek_to, self._seek_to = self._seek_to, None
                    if seek_to is not None:
                        reader.seek(seek_to)
                        index = seek_to
                        next_time = time.perf_counter()
                    frame = reader.read()
                    if frame is None:
                        self.ended.emit()
                        return
                    index += 1
                    if self.frames.put(frame):
                        self.frameAvailable.emit()
                    self.position.emit(index, total)
                    next_time += interval
                    delay = next_time - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_time = time.perf_counter()  # running late: don't try to catch up
        except BaseException as exc:  # noqa: BLE001
            self.report(exc)
