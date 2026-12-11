"""Video reading/writing, FPS, statistics and the frame-by-frame pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from core.detection_manager import DetectionAccumulator
from core.detector import Detection, DetectionResult
from core.errors import InvalidVideoError, UnsupportedFormatError
from core.video_processor import FPSCounter, VideoReader, VideoWriter, process_video, read_video_info


def test_writer_and_reader_round_trip(tmp_path):
    with VideoWriter(tmp_path / "clip.mp4", 25, (64, 48)) as writer:
        for i in range(10):
            writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    assert writer.frames_written == 10 and writer.path.exists()

    info, first = read_video_info(writer.path)
    assert (info.width, info.height) == (64, 48)
    assert info.fps == pytest.approx(25, abs=0.5)
    assert info.frame_count == 10
    assert info.duration_s == pytest.approx(0.4, abs=0.05)
    assert first.shape == (48, 64, 3)
    with VideoReader(writer.path) as reader:
        assert sum(1 for _ in reader) == 10


def test_writer_resizes_mismatched_frames(tmp_path):
    with VideoWriter(tmp_path / "clip.mp4", 10, (64, 48)) as writer:
        writer.write(np.zeros((100, 100, 3), np.uint8))
    info, _ = read_video_info(writer.path)
    assert (info.width, info.height) == (64, 48)


def test_reader_seek(sample_video):
    with VideoReader(sample_video) as reader:
        reader.seek(5)
        assert reader.read() is not None
        assert reader.position == 6


def test_corrupted_video_raises(tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"\x00\x01garbage" * 500)
    with pytest.raises(InvalidVideoError):
        VideoReader(bad)


def test_missing_and_unsupported_videos(tmp_path):
    with pytest.raises(InvalidVideoError, match="does not exist"):
        VideoReader(tmp_path / "missing.mp4")
    other = tmp_path / "clip.xyz"
    other.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        VideoReader(other)


def test_fps_counter():
    counter = FPSCounter(window=5)
    assert counter.fps == 0.0
    for i in range(5):
        counter.tick(now=i * 0.1)  # 10 frames per second
    assert counter.fps == pytest.approx(10.0)
    counter.reset()
    assert counter.fps == 0.0


def test_accumulator_tracks_peaks_and_totals():
    acc = DetectionAccumulator()

    def frame(*classes):
        return DetectionResult([Detection(cid, name, 0.9, (0, 0, 5, 5)) for cid, name in classes], 10.0)

    acc.update(frame((0, "person"), (0, "person")))
    acc.update(frame((0, "person"), (2, "car")))
    acc.update(frame())
    assert acc.frames == 3
    assert acc.total_detections == 4
    assert acc.class_peaks == {"person": 2, "car": 1}
    assert acc.estimated_objects == 3
    assert acc.peak_objects == 2 and acc.last_objects == 0
    assert acc.avg_inference_ms == pytest.approx(10.0)
    assert list(acc.peaks_sorted) == ["person", "car"]


@pytest.mark.model
def test_process_video_annotates_every_frame(detector, sample_video, tmp_path):
    updates = []
    summary = process_video(detector, sample_video, tmp_path / "out" / "result.mp4",
                            on_frame=lambda u: updates.append((u.index, u.total, u.result.total)))
    assert summary.completed
    assert summary.frames_processed == summary.total_frames == 12
    assert [u[0] for u in updates] == list(range(1, 13))
    assert summary.stats.class_peaks.get("person", 0) >= 2
    assert summary.output_path is not None
    info, _ = read_video_info(summary.output_path)
    assert info.frame_count == 12 and (info.width, info.height) == (480, 640)


@pytest.mark.model
def test_process_video_can_be_stopped(detector, sample_video, tmp_path):
    processed = []
    summary = process_video(detector, sample_video, tmp_path / "partial.mp4",
                            on_frame=lambda u: processed.append(u.index),
                            should_stop=lambda: len(processed) >= 4)
    assert not summary.completed
    assert summary.frames_processed == 4
    assert read_video_info(summary.output_path)[0].frame_count == 4


@pytest.mark.model
def test_process_video_without_output_and_live_thresholds(detector, sample_video):
    calls = []

    def params():
        calls.append(1)
        return 0.9, 0.45

    summary = process_video(detector, sample_video, None, get_params=params)
    assert summary.output_path is None
    assert len(calls) == 12  # thresholds are re-read for every frame
