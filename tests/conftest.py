"""Shared fixtures. Tests never touch the user's real settings, history or outputs."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# Must be set before any Qt or VisionLab import.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ["VISIONLAB_HOME"] = tempfile.mkdtemp(prefix="visionlab_tests_")

from core.detector import ObjectDetector  # noqa: E402
from core.errors import ModelLoadError  # noqa: E402
from utils.config import DEFAULT_MODEL, get_paths  # noqa: E402


@pytest.fixture(scope="session")
def models_dir() -> Path:
    return get_paths().models_dir


@pytest.fixture(scope="session")
def detector(models_dir) -> ObjectDetector:
    """A loaded YOLO11n detector on the CPU (downloads weights once if needed)."""
    det = ObjectDetector(DEFAULT_MODEL, models_dir, device="cpu")
    try:
        det.load()
    except ModelLoadError as exc:  # includes ModelDownloadError (no network)
        pytest.skip(f"YOLO weights unavailable: {exc.message}")
    return det


@pytest.fixture(scope="session")
def bus_image_path() -> Path:
    """Street photo shipped with Ultralytics (4 people and a bus)."""
    from ultralytics.utils import ASSETS
    return Path(ASSETS) / "bus.jpg"


@pytest.fixture(scope="session")
def bus_image(bus_image_path) -> np.ndarray:
    from core.image_processor import load_image
    return load_image(bus_image_path)


@pytest.fixture
def sample_video(tmp_path, bus_image) -> Path:
    """A 12-frame, 10 fps MP4 built from the bus photo (shifted slightly each frame)."""
    from core.video_processor import VideoWriter
    size = (480, 640)  # width, height (portrait like the photo)
    base = cv2.resize(bus_image, size)
    with VideoWriter(tmp_path / "street.mp4", 10, size) as writer:
        for i in range(12):
            writer.write(np.roll(base, i * 2, axis=1))
    return writer.path
