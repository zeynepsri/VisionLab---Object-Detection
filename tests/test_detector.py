"""Detector tests: pure helpers (no model) and real YOLO inference (model marker)."""

from __future__ import annotations

import numpy as np
import pytest

from core import detector as detector_module
from core.detector import (Detection, DetectionResult, ObjectDetector, extract_detections, filter_by_confidence,
                           resolve_device)
from core.errors import InvalidImageError, ModelDownloadError, ModelLoadError

NAMES = {0: "person", 1: "bicycle", 2: "car"}


# --------------------------------------------------------------------------- #
# Bounding box extraction
# --------------------------------------------------------------------------- #
def test_extract_detections_converts_raw_arrays():
    boxes = np.array([[10.4, 20.6, 110.2, 220.9], [5, 5, 50, 60]], dtype=np.float32)
    dets = extract_detections(boxes, np.array([0.91, 0.42]), np.array([0, 2]), NAMES)
    assert dets == [
        Detection(0, "person", pytest.approx(0.91), (10, 21, 110, 221)),
        Detection(2, "car", pytest.approx(0.42), (5, 5, 50, 60)),
    ]
    assert dets[0].width == 100 and dets[0].height == 200 and dets[0].area == 20000


def test_extract_detections_clips_to_image_bounds():
    dets = extract_detections(np.array([[-15, -3, 700, 500]]), np.array([0.8]), np.array([1]), NAMES,
                              image_size=(640, 480))
    assert dets[0].bbox == (0, 0, 640, 480)


def test_extract_detections_drops_degenerate_boxes():
    boxes = np.array([[10, 10, 10, 50], [10, 10, 50, 10], [0, 0, 5, 5]])
    dets = extract_detections(boxes, np.array([0.9, 0.9, 0.9]), np.array([0, 0, 0]), NAMES)
    assert [d.bbox for d in dets] == [(0, 0, 5, 5)]


def test_extract_detections_handles_empty_and_unknown_class():
    assert extract_detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0), NAMES) == []
    dets = extract_detections(np.array([[0, 0, 10, 10]]), np.array([0.5]), np.array([42]), NAMES)
    assert dets[0].class_name == "class_42"
    # names given as a list also work
    dets = extract_detections(np.array([[0, 0, 10, 10]]), np.array([0.5]), np.array([1]), ["a", "b"])
    assert dets[0].class_name == "b"


def test_extract_detections_rejects_mismatched_arrays():
    with pytest.raises(ValueError):
        extract_detections(np.zeros((2, 4)), np.zeros(1), np.zeros(2), NAMES)


# --------------------------------------------------------------------------- #
# Confidence filtering and result helpers
# --------------------------------------------------------------------------- #
def _det(conf: float, cls: int = 0) -> Detection:
    return Detection(cls, NAMES[cls], conf, (0, 0, 10, 10))


def test_filter_by_confidence_keeps_scores_at_or_above_threshold():
    dets = [_det(0.2), _det(0.5), _det(0.75), _det(0.9)]
    assert [d.confidence for d in filter_by_confidence(dets, 0.5)] == [0.5, 0.75, 0.9]
    assert filter_by_confidence(dets, 0.0) == dets
    assert filter_by_confidence(dets, 1.0) == []


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_filter_by_confidence_rejects_invalid_threshold(bad):
    with pytest.raises(ValueError):
        filter_by_confidence([_det(0.5)], bad)


def test_detection_result_counts_and_filtering():
    result = DetectionResult([_det(0.9, 0), _det(0.3, 0), _det(0.8, 2)], 12.5, (640, 480), "yolo11n.pt")
    assert result.total == 3
    assert result.counts_by_class == {"person": 2, "car": 1}
    assert list(result.counts_by_class) == ["person", "car"]  # most frequent first
    assert result.class_ids == {"person": 0, "car": 2}
    filtered = result.filtered(0.5)
    assert filtered.total == 2 and filtered.counts_by_class == {"person": 1, "car": 1}


# --------------------------------------------------------------------------- #
# Device selection
# --------------------------------------------------------------------------- #
def test_resolve_device_cpu_and_auto_without_gpu(monkeypatch):
    monkeypatch.setattr(detector_module, "cuda_available", lambda: False)
    assert resolve_device("cpu") == ("cpu", None)
    assert resolve_device("auto") == ("cpu", None)


def test_resolve_device_falls_back_to_cpu_when_gpu_missing(monkeypatch):
    monkeypatch.setattr(detector_module, "cuda_available", lambda: False)
    device, warning = resolve_device("cuda:0")
    assert device == "cpu"
    assert warning and "CPU" in warning


# --------------------------------------------------------------------------- #
# Model initialisation errors (no network needed)
# --------------------------------------------------------------------------- #
def test_missing_custom_model_raises(tmp_path):
    det = ObjectDetector(str(tmp_path / "does_not_exist.pt"), tmp_path)
    with pytest.raises(ModelLoadError, match="does not exist"):
        det.load()
    assert not det.is_loaded


def test_missing_weights_with_download_disabled_raises(tmp_path):
    det = ObjectDetector("yolo11n.pt", tmp_path, allow_download=False)
    with pytest.raises(ModelLoadError, match="download is disabled"):
        det.load()


def test_failed_download_raises_model_download_error(tmp_path, monkeypatch):
    import ultralytics.utils.downloads as downloads

    def offline(*_args, **_kwargs):
        raise ConnectionError("Internet connection not available")

    monkeypatch.setattr(downloads, "attempt_download_asset", offline)
    det = ObjectDetector("yolo11n.pt", tmp_path)
    with pytest.raises(ModelDownloadError) as info:
        det.load()
    assert "internet connection" in info.value.message.lower()


def test_corrupted_weights_raise_model_load_error(tmp_path):
    bad = tmp_path / "broken.pt"
    bad.write_bytes(b"this is not a pytorch file" * 100)
    with pytest.raises(ModelLoadError, match="could not be loaded"):
        ObjectDetector(str(bad), tmp_path).load()


# --------------------------------------------------------------------------- #
# Real inference
# --------------------------------------------------------------------------- #
@pytest.mark.model
def test_model_initialization(detector):
    assert detector.is_loaded
    assert detector.device == "cpu"
    assert len(detector.class_names) == 80
    assert detector.class_names[0] == "person"


@pytest.mark.model
def test_detects_people_and_bus(detector, bus_image):
    result = detector.detect(bus_image, confidence=0.25, iou=0.45)
    counts = result.counts_by_class
    assert counts.get("person", 0) >= 3
    assert counts.get("bus", 0) == 1
    assert result.inference_ms > 0
    h, w = bus_image.shape[:2]
    assert result.image_size == (w, h)
    for det in result.detections:
        x1, y1, x2, y2 = det.bbox
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert det.confidence >= 0.25
    confidences = [d.confidence for d in result.detections]
    assert confidences == sorted(confidences, reverse=True)


@pytest.mark.model
def test_higher_confidence_threshold_returns_subset(detector, bus_image):
    low = detector.detect(bus_image, confidence=0.25)
    high = detector.detect(bus_image, confidence=0.8)
    assert 0 < high.total < low.total
    assert all(d.confidence >= 0.8 for d in high.detections)


@pytest.mark.model
def test_blank_image_has_no_detections(detector):
    result = detector.detect(np.full((480, 640, 3), 127, dtype=np.uint8), confidence=0.25)
    assert result.total == 0 and result.counts_by_class == {}


@pytest.mark.model
def test_grayscale_and_rgba_inputs_are_accepted(detector, bus_image):
    gray = bus_image[:, :, 1].copy()
    rgba = np.dstack([bus_image, np.full(bus_image.shape[:2], 255, np.uint8)])
    assert detector.detect(gray).image_size == detector.detect(rgba).image_size


@pytest.mark.model
@pytest.mark.parametrize("bad", [np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10, 3), np.float32), "not an image"])
def test_invalid_input_raises(detector, bad):
    with pytest.raises(InvalidImageError):
        detector.detect(bad)
