"""Webcam tests. Hardware tests are skipped automatically when no camera is available."""

from __future__ import annotations

import pytest

from core.camera_manager import Camera, CameraDevice, list_cameras, with_friendly_names
from core.errors import CameraError


def test_friendly_names_only_applied_when_counts_match():
    devices = [CameraDevice(0, "Camera 0"), CameraDevice(2, "Camera 2")]
    assert with_friendly_names(devices, ["Front", "USB"]) == [CameraDevice(0, "Front"), CameraDevice(2, "USB")]
    assert with_friendly_names(devices, ["Front"]) == devices


def test_unavailable_camera_raises_friendly_error():
    with pytest.raises(CameraError) as info:
        Camera(97)
    assert "could not be opened" in info.value.message


@pytest.fixture(scope="module")
def camera_index() -> int:
    cameras = list_cameras(max_index=3)
    if not cameras:
        pytest.skip("No webcam available on this machine")
    return cameras[0].index


@pytest.mark.hardware
def test_camera_delivers_frames_and_releases(camera_index):
    with Camera(camera_index) as cam:
        frame = cam.read()
        assert frame.ndim == 3 and frame.shape[2] == 3
        assert (frame.shape[1], frame.shape[0]) == (cam.width, cam.height)
    assert cam._cap is None  # released
    with Camera(camera_index) as cam:  # can be reopened after release
        assert cam.read() is not None


@pytest.mark.hardware
@pytest.mark.model
def test_live_detection_on_camera_frames(camera_index, detector):
    with Camera(camera_index) as cam:
        results = [detector.detect(cam.read()) for _ in range(5)]
    assert all(r.image_size == (cam.width, cam.height) for r in results)
