"""Image loading/validation and drawing tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from core.detector import Detection
from core.errors import InvalidImageError, UnsupportedFormatError
from core.image_processor import class_color_bgr, class_color_hex, draw_detections, load_image


def _write_png(path, image):
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(str(path))
    return path


def test_loads_image_as_bgr(tmp_path):
    red = np.zeros((40, 60, 3), np.uint8)
    red[:, :, 2] = 255  # BGR red
    image = load_image(_write_png(tmp_path / "red.png", red))
    assert image.shape == (40, 60, 3) and image.dtype == np.uint8
    assert image[0, 0].tolist() == [0, 0, 255]


def test_loads_real_photo(bus_image_path):
    image = load_image(bus_image_path)
    assert image.shape == (1080, 810, 3)


def test_loads_path_with_unicode_characters(tmp_path):
    folder = tmp_path / "görüntü_画像"
    folder.mkdir()
    path = _write_png(folder / "örnek.png", np.full((20, 20, 3), 200, np.uint8))
    assert load_image(path).shape == (20, 20, 3)


def test_applies_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90° CW to display"
    Image.new("RGB", (80, 40), (10, 200, 30)).save(path, exif=exif)
    assert load_image(path).shape[:2] == (80, 40)  # height and width swapped


def test_corrupted_image_raises(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"\xff\xd8 definitely not a jpeg" * 10)
    with pytest.raises(InvalidImageError, match="could not be read"):
        load_image(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(InvalidImageError, match="empty"):
        load_image(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(InvalidImageError, match="does not exist"):
        load_image(tmp_path / "missing.jpg")


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(UnsupportedFormatError):
        load_image(path)


def test_tiny_image_is_rejected(tmp_path):
    with pytest.raises(InvalidImageError, match="too small"):
        load_image(_write_png(tmp_path / "tiny.png", np.zeros((4, 4, 3), np.uint8)))


def test_draw_detections_returns_annotated_copy():
    image = np.zeros((200, 300, 3), np.uint8)
    det = Detection(0, "person", 0.87, (50, 60, 150, 180))
    out = draw_detections(image, [det])
    assert image.sum() == 0, "input must not be modified"
    assert out.shape == image.shape
    # Lines are anti-aliased, so look for the class colour near the box's left edge.
    edge = out[120, 47:54].astype(int)
    assert np.abs(edge - np.array(class_color_bgr(0))).sum(axis=1).min() < 60
    assert out[120, 100].tolist() == [0, 0, 0]  # inside the box stays untouched
    assert out[60 - 5, 60].sum() > 0  # label drawn above the box


def test_draw_without_labels_only_draws_boxes():
    image = np.zeros((200, 300, 3), np.uint8)
    out = draw_detections(image, [Detection(2, "car", 0.5, (50, 60, 150, 180))], show_labels=False)
    assert out[40:58, 50:150].sum() == 0  # nothing above the box


def test_draw_with_no_detections_is_identity():
    image = np.random.default_rng(0).integers(0, 255, (50, 50, 3), dtype=np.uint8)
    out = draw_detections(image, [])
    assert np.array_equal(out, image) and out is not image


def test_class_colors_are_stable_and_distinct_for_common_classes():
    assert class_color_hex(0) == class_color_hex(0)
    common = [0, 2, 5, 7, 1, 3, 16, 15]  # person, car, bus, truck, bicycle, motorcycle, dog, cat
    assert len({class_color_hex(c) for c in common}) == len(common)
