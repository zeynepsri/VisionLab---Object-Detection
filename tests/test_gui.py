"""GUI integration tests (headless): real detection through the actual pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication, QFileDialog

from app import styles
from app.app_context import AppContext
from app.main_window import MainWindow
from core.detection_manager import DetectionManager
from utils.config import AppPaths, AppSettings, get_paths

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    paths = AppPaths(home=tmp_path, models_dir=get_paths().models_dir)
    ctx = AppContext(DetectionManager(paths))
    ctx.manager.save_settings(AppSettings(device="cpu"))
    ctx.apply_theme()
    errors: list[tuple[str, str]] = []
    # Replace modal dialogs with recorders so tests never block.
    for module in ("app.views.image_detection", "app.views.video_detection", "app.views.live_detection"):
        monkeypatch.setattr(f"{module}.show_error", lambda _parent, title, msg: errors.append((title, msg)))
    win = MainWindow(ctx)
    win.errors = errors
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()


def test_window_builds_and_navigates(window, qtbot):
    assert window.windowTitle().startswith("VisionLab")
    assert (window.width(), window.height()) == (1440, 900)
    for index in range(window.pages.count()):
        window.sidebar.buttons[index].click()
        assert window.pages.currentIndex() == index
        assert window.sidebar.buttons[index].isChecked()


def test_buttons_disabled_until_input(window):
    page = window.image_page
    assert not page.detect_btn.isEnabled() and not page.export_btn.isEnabled()
    video = window.video_page
    assert not video.start_btn.isEnabled() and not video.stop_btn.isEnabled() and not video.export_btn.isEnabled()


def test_invalid_image_shows_error(window, tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"nope" * 50)
    window.image_page.load_path(str(bad))
    assert window.errors and window.errors[-1][0] == "Invalid image"
    assert window.image_page.image is None


@pytest.mark.model
def test_image_detection_end_to_end(window, qtbot, bus_image_path, tmp_path, monkeypatch):
    page = window.image_page
    window.show_page(1)
    page.load_path(str(bus_image_path))
    assert page.detect_btn.isEnabled()

    page.detect_btn.click()
    assert page.busy and not page.detect_btn.isEnabled()  # GUI thread is free while the worker runs
    qtbot.waitUntil(lambda: not page.busy, timeout=120_000)
    assert not window.errors
    result = page.result
    assert result is not None and result.counts_by_class.get("bus") == 1
    assert page.results.table.rowCount() == result.total
    assert page.results.total_tile.value_label.text() == str(result.total)

    history = window.ctx.manager.history
    assert len(history.records) == 1 and history.records[0].source_type == "image"

    # Re-detecting the same image updates its history entry instead of adding one.
    page.conf_slider.set_value(0.8)
    page.detect()
    qtbot.waitUntil(lambda: not page.busy and page.result is not result, timeout=120_000)
    assert len(history.records) == 1 and history.records[0].objects == page.result.total < result.total

    target = tmp_path / "exported.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    page.export_btn.click()
    assert target.exists() and target.stat().st_size > 0
    assert history.records[0].output_path == str(target)


@pytest.mark.model
def test_video_detection_end_to_end(window, qtbot, sample_video, tmp_path, monkeypatch):
    page = window.video_page
    window.show_page(2)
    page.load_path(str(sample_video))
    assert page.info is not None and page.info.frame_count == 12
    page.start_btn.click()
    assert page.detecting and page.stop_btn.isEnabled() and not page.browse_btn.isEnabled()
    qtbot.waitUntil(lambda: not page.detecting, timeout=180_000)
    assert not window.errors
    assert page.processed_path and Path(page.processed_path).exists()
    assert page.progress.value() == 1000
    assert page.export_btn.isEnabled()

    target = tmp_path / "exported.mp4"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    page.export_btn.click()
    assert target.exists() and target.stat().st_size == Path(page.processed_path).stat().st_size
    record = window.ctx.manager.history.records[-1]
    assert record.source_type == "video" and record.frames == 12 and record.output_path == str(target)


@pytest.mark.model
def test_video_detection_can_be_stopped(window, qtbot, sample_video):
    page = window.video_page
    page.load_path(str(sample_video))
    page.start_detection()
    qtbot.waitUntil(lambda: page.frames_tile.value_label.text() not in ("0", ""), timeout=120_000)
    page.stop_detection()
    qtbot.waitUntil(lambda: not page.detecting, timeout=60_000)
    assert page.start_btn.isEnabled() and not page.stop_btn.isEnabled()


def test_preview_playback_starts_and_stops(window, qtbot, sample_video):
    page = window.video_page
    window.show_page(2)
    page.load_path(str(sample_video))
    page.play_btn.click()
    assert page.playing
    qtbot.waitUntil(lambda: page._position > 0, timeout=10_000)
    page.play_btn.click()
    assert not page.playing


def test_settings_save_applies_theme_and_thresholds(window, qtbot):
    page = window.settings_page
    window.show_page(5)
    page.theme_combo.setCurrentText("Studio Graphite")
    page.conf_slider.set_value(0.4)
    assert page.dirty_label.text()
    page.save_btn.click()
    s = window.ctx.settings
    assert s.theme == "Studio Graphite" and s.confidence == 0.4
    assert styles.theme().name == "Studio Graphite"
    assert "#161618" in QApplication.instance().styleSheet()
    # Pages pick up the new default threshold.
    assert window.image_page.conf_slider.value() == 0.4
    page.reset_btn.click()
    assert window.ctx.settings.theme == AppSettings().theme
