"""File validation, naming and export tests."""

from __future__ import annotations

import re

import cv2
import numpy as np
import pytest

from core.errors import ExportError, UnsupportedFormatError
from utils.file_handler import (build_output_path, clear_directory, copy_file, ensure_directory, format_duration,
                                human_size, is_image_file, is_video_file, safe_stem, save_image, unique_path,
                                validate_extension)


def test_extension_checks_are_case_insensitive():
    assert is_image_file("photo.JPG") and is_image_file("a/b/c.webp")
    assert not is_image_file("clip.mp4")
    assert is_video_file("CLIP.MOV") and not is_video_file("photo.png")


def test_validate_extension():
    assert validate_extension("x.png", "image").name == "x.png"
    with pytest.raises(UnsupportedFormatError, match="not a supported video"):
        validate_extension("x.png", "video")
    with pytest.raises(UnsupportedFormatError, match="no extension"):
        validate_extension("README", "image")


def test_unique_path_never_overwrites(tmp_path):
    first = tmp_path / "out.jpg"
    assert unique_path(first) == first
    first.write_bytes(b"x")
    second = unique_path(first)
    assert second.name == "out_1.jpg"
    second.write_bytes(b"x")
    assert unique_path(first).name == "out_2.jpg"


def test_build_output_path(tmp_path):
    path = build_output_path(tmp_path, "my holiday photo!.jpeg", "_detected", "png")
    assert path.parent == tmp_path
    assert re.fullmatch(r"my_holiday_photo_detected_\d{8}_\d{6}\.png", path.name)
    assert safe_stem("???.jpg") == "output"


@pytest.mark.parametrize("ext", [".jpg", ".png", ".bmp", ".webp"])
def test_save_image_round_trip(tmp_path, ext):
    image = np.zeros((30, 40, 3), np.uint8)
    image[:, :20] = (255, 0, 0)
    saved = save_image(image, tmp_path / "nested" / "dir" / f"result{ext}")
    assert saved.exists() and saved.stat().st_size > 0
    loaded = cv2.imdecode(np.fromfile(str(saved), np.uint8), cv2.IMREAD_COLOR)
    assert loaded.shape == image.shape


def test_save_image_to_unicode_folder(tmp_path):
    saved = save_image(np.zeros((10, 10, 3), np.uint8), tmp_path / "çıktılar" / "sonuç.png")
    assert saved.exists()


def test_save_image_rejects_bad_extension_and_empty_image(tmp_path):
    with pytest.raises(ExportError):
        save_image(np.zeros((10, 10, 3), np.uint8), tmp_path / "result.gif")
    with pytest.raises(ExportError, match="no image"):
        save_image(np.zeros((0,), np.uint8), tmp_path / "result.png")


def test_ensure_directory_fails_when_path_is_a_file(tmp_path):
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(ExportError):
        ensure_directory(blocker)
    with pytest.raises(ExportError):
        save_image(np.zeros((10, 10, 3), np.uint8), blocker / "out.png")


def test_copy_file(tmp_path):
    src = tmp_path / "video.mp4"
    src.write_bytes(b"data" * 100)
    dst = copy_file(src, tmp_path / "exports" / "copy.mp4")
    assert dst.read_bytes() == src.read_bytes()
    with pytest.raises(ExportError, match="no longer exists"):
        copy_file(tmp_path / "missing.mp4", tmp_path / "x.mp4")


def test_clear_directory(tmp_path):
    for i in range(3):
        (tmp_path / f"f{i}.tmp").write_text("x")
    (tmp_path / "sub").mkdir()
    assert clear_directory(tmp_path) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["sub"]
    assert clear_directory(tmp_path / "missing") == 0


def test_formatting_helpers():
    assert human_size(512) == "512 B"
    assert human_size(2048) == "2.0 KB"
    assert human_size(5 * 1024 ** 2) == "5.0 MB"
    assert format_duration(5) == "00:05"
    assert format_duration(125) == "02:05"
    assert format_duration(3725) == "1:02:05"
