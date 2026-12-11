"""Video reading/writing and the frame-by-frame detection pipeline.

:func:`process_video` is the GUI-independent pipeline; the Qt worker simply wraps
it with callbacks for progress, pausing and stopping.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.detection_manager import DetectionAccumulator
from core.detector import DetectionResult, ObjectDetector
from core.errors import ExportError, InvalidVideoError
from core.image_processor import draw_detections
from utils.file_handler import validate_extension
from utils.logger import get_logger

logger = get_logger("video")


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def name(self) -> str:
        return Path(self.path).name


class FPSCounter:
    """Frames-per-second over a sliding window of recent frame timestamps."""

    def __init__(self, window: int = 30):
        self._times: deque[float] = deque(maxlen=max(2, window))

    def tick(self, now: float | None = None) -> float:
        self._times.append(time.perf_counter() if now is None else now)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def reset(self) -> None:
        self._times.clear()


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _open_capture(path: Path) -> tuple[cv2.VideoCapture, Path | None]:
    """Open a capture; returns ``(capture, temp_copy)``.

    OpenCV's FFmpeg backend cannot open some non-ASCII paths on Windows, so in that
    case the file is copied to a temporary ASCII path first.
    """
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap, None
    cap.release()
    if str(path).isascii():
        return cv2.VideoCapture(), None
    tmp_dir = Path(tempfile.mkdtemp(prefix="visionlab_"))
    tmp = tmp_dir / f"input{path.suffix.lower()}"
    shutil.copy2(path, tmp)
    return cv2.VideoCapture(str(tmp)), tmp


class VideoReader:
    """Validated, iterable wrapper around ``cv2.VideoCapture`` (use as a context manager)."""

    def __init__(self, path: str | os.PathLike):
        p = Path(path)
        if not p.is_file():
            raise InvalidVideoError(f"The video “{p.name}” does not exist.")
        validate_extension(p, "video")
        self.path = p
        self._cap, self._temp_copy = _open_capture(p)
        if not self._cap.isOpened():
            self.release()
            raise InvalidVideoError(f"“{p.name}” could not be opened. The file may be corrupted or "
                                    "use a codec that is not supported.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.release()
            raise InvalidVideoError(f"“{p.name}” does not contain readable video frames.")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1.0 <= fps <= 240.0 else 30.0
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.info = VideoInfo(str(p), frame.shape[1], frame.shape[0], float(fps), max(0, count))
        self.first_frame = frame

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return frame if ok and frame is not None else None

    def seek(self, frame_index: int) -> None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))

    @property
    def position(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def release(self) -> None:
        if getattr(self, "_cap", None) is not None:
            self._cap.release()
        if getattr(self, "_temp_copy", None) is not None:
            shutil.rmtree(self._temp_copy.parent, ignore_errors=True)
            self._temp_copy = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def read_video_info(path: str | os.PathLike) -> tuple[VideoInfo, np.ndarray]:
    """Return the video's properties and its first frame."""
    with VideoReader(path) as reader:
        return reader.info, reader.first_frame


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
class VideoWriter:
    """MP4 writer with an AVI fallback when the MP4 encoder is unavailable."""

    def __init__(self, path: str | os.PathLike, fps: float, size: tuple[int, int]):
        self.size = (int(size[0]), int(size[1]))
        self.frames_written = 0
        requested = Path(path)
        requested.parent.mkdir(parents=True, exist_ok=True)
        attempts = [(requested.with_suffix(".mp4"), "mp4v"), (requested.with_suffix(".avi"), "MJPG")]
        self._writer = None
        for candidate, codec in attempts:
            writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*codec), float(fps), self.size)
            if writer.isOpened():
                self._writer, self.path = writer, candidate
                break
            writer.release()
        if self._writer is None:
            raise ExportError(f"A video file could not be created in “{requested.parent}”. "
                              "Check that the folder is writable.")

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        self._writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@dataclass
class FrameUpdate:
    """Passed to the ``on_frame`` callback after each processed frame."""

    index: int
    total: int
    annotated: np.ndarray
    result: DetectionResult
    fps: float
    stats: DetectionAccumulator


@dataclass
class VideoSummary:
    output_path: str | None
    frames_processed: int
    total_frames: int
    completed: bool
    elapsed_s: float
    stats: DetectionAccumulator


def process_video(
    detector: ObjectDetector,
    input_path: str | os.PathLike,
    output_path: str | os.PathLike | None,
    confidence: float = 0.25,
    iou: float = 0.45,
    draw_options: dict | None = None,
    on_frame: Callable[[FrameUpdate], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    get_params: Callable[[], tuple[float, float]] | None = None,
) -> VideoSummary:
    """Run detection on every frame of a video, optionally writing an annotated copy.

    ``should_stop`` is polled before each frame (it may also block to implement
    pausing). ``get_params`` lets the caller change thresholds while running.
    """
    draw_options = draw_options or {}
    stats = DetectionAccumulator()
    fps_counter = FPSCounter()
    start = time.perf_counter()
    processed = 0
    completed = False
    written_path: str | None = None

    with VideoReader(input_path) as reader:
        info = reader.info
        writer = VideoWriter(output_path, info.fps, (info.width, info.height)) if output_path else None
        try:
            for frame in reader:
                if should_stop is not None and should_stop():
                    break
                if get_params is not None:
                    confidence, iou = get_params()
                result = detector.detect(frame, confidence, iou)
                annotated = draw_detections(frame, result.detections, **draw_options)
                if writer is not None:
                    writer.write(annotated)
                processed += 1
                stats.update(result)
                fps = fps_counter.tick()
                if on_frame is not None:
                    on_frame(FrameUpdate(processed, info.frame_count, annotated, result, fps, stats))
            else:
                completed = True
        finally:
            if writer is not None:
                writer.release()
                written_path = str(writer.path) if writer.frames_written else None
                if not writer.frames_written:
                    Path(writer.path).unlink(missing_ok=True)

    elapsed = time.perf_counter() - start
    logger.info("Processed %d/%d frames of %s in %.1fs (completed=%s)", processed, info.frame_count,
                Path(input_path).name, elapsed, completed)
    return VideoSummary(written_path, processed, info.frame_count, completed, elapsed, stats)
