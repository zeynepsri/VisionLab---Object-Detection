"""Security and privacy guards."""

from __future__ import annotations

import os

import pytest


def test_ultralytics_runs_without_analytics_or_auto_install():
    import core.detector  # noqa: F401 - sets the defaults on import
    assert os.environ["YOLO_OFFLINE"] == "1"
    assert os.environ["YOLO_AUTOINSTALL"] == "false"
    from ultralytics.utils import AUTOINSTALL, events
    core.detector._disable_ultralytics_analytics()
    assert events.events.enabled is False and AUTOINSTALL is False


@pytest.mark.parametrize("name, ok", [
    ("result.jpg", True), ("clip.MP4", True), ("run.exe", False), ("script.bat", False),
    ("macro.docm", False), ("noextension", False),
])
def test_history_only_opens_exported_media(tmp_path, name, ok):
    from app.views.common import is_openable_output
    path = tmp_path / name
    path.write_bytes(b"x")
    assert is_openable_output(path) is ok


def test_missing_output_is_not_openable(tmp_path):
    from app.views.common import is_openable_output
    assert not is_openable_output(tmp_path / "gone.jpg")


# --------------------------------------------------------------------------- #
# Packaged (PyInstaller) build
# --------------------------------------------------------------------------- #
def test_packaged_app_keeps_user_data_in_localappdata(monkeypatch, tmp_path):
    from utils import config

    monkeypatch.setattr(config, "FROZEN", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.default_home() == tmp_path / "VisionLab"


def test_source_run_keeps_user_data_in_project(monkeypatch):
    from utils import config

    monkeypatch.setattr(config, "FROZEN", False)
    assert config.default_home() == config.PROJECT_ROOT


def test_packaged_app_copies_bundled_weights(monkeypatch, tmp_path):
    from core import detector
    from utils import config

    bundled = tmp_path / "bundle"
    bundled.mkdir()
    (bundled / "yolo11n.pt").write_bytes(b"weights")
    monkeypatch.setattr(config, "FROZEN", True)
    monkeypatch.setattr(config, "BUNDLED_MODELS_DIR", bundled)
    det = detector.ObjectDetector("yolo11n.pt", tmp_path / "models", device="cpu")
    det._copy_bundled(det.weights_path())
    assert det.weights_path().read_bytes() == b"weights"
