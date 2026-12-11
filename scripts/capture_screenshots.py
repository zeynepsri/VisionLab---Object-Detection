"""Render every page of VisionLab and save screenshots (used for the README).

Runs the real application window, loads a sample image and video, runs real
detection and grabs each page. Works headless:

    $env:QT_QPA_PLATFORM = "offscreen"; python scripts/capture_screenshots.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Keep the user's real settings/history untouched.
os.environ.setdefault("VISIONLAB_HOME", tempfile.mkdtemp(prefix="visionlab_shots_"))

from PyQt6.QtCore import QEventLoop, QTimer  # noqa: E402
from PyQt6.QtGui import QFont  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from app.app_context import AppContext  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from core.detection_manager import DetectionManager  # noqa: E402
from core.image_processor import load_image  # noqa: E402
from core.video_processor import VideoWriter  # noqa: E402
from utils.config import get_paths  # noqa: E402
from utils.logger import setup_logging  # noqa: E402

OUT = ROOT / "assets" / "images" / "screenshots"


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(condition, timeout_s: float = 120) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        if condition():
            return True
        wait(100)
    return False


def make_sample_video(path: Path) -> Path:
    from ultralytics.utils import ASSETS
    import cv2
    frames = [load_image(ASSETS / "bus.jpg"), load_image(ASSETS / "zidane.jpg")]
    size = (960, 540)
    with VideoWriter(path, 15, size) as writer:
        for frame in frames:
            frame = cv2.resize(frame, size)
            for i in range(30):  # slow pan so the video is not static
                shift = cv2.warpAffine(frame, __import__("numpy").float32([[1, 0, i - 15], [0, 1, 0]]), size)
                writer.write(shift)
    return writer.path


def main() -> int:
    paths = get_paths().ensure()
    setup_logging(paths.logs_dir)
    app = QApplication(sys.argv)
    font = QFont()
    font.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Arial"])
    font.setPointSizeF(10)
    app.setFont(font)
    ctx = AppContext(DetectionManager(paths))
    ctx.apply_theme()
    window = MainWindow(ctx)
    window.resize(1440, 900)
    window.show()
    ctx.preload_model()
    wait_until(lambda: ctx.devices is not None, 60)
    OUT.mkdir(parents=True, exist_ok=True)

    def shot(name: str) -> None:
        wait(400)
        for toast in window.toasts.toasts:  # keep screenshots clean
            toast.hide()
        window.grab().save(str(OUT / f"{name}.png"))
        print("saved", name)

    from ultralytics.utils import ASSETS

    # Image detection
    window.show_page(1)
    window.image_page.load_path(str(ASSETS / "bus.jpg"))
    window.image_page.detect()
    assert wait_until(lambda: window.image_page.result is not None and not window.image_page.busy)
    shot("image_detection")

    # Video detection
    video = make_sample_video(paths.cache_dir / "sample_street.mp4")
    window.show_page(2)
    window.video_page.load_path(str(video))
    window.video_page.start_detection()
    assert wait_until(lambda: window.video_page.detector_worker is None and window.video_page.processed_path)
    shot("video_detection")

    window.show_page(0)
    shot("dashboard")
    window.show_page(4)
    shot("history")
    window.show_page(5)
    shot("settings")
    window.show_page(6)
    shot("about")
    window.show_page(3)
    wait_until(lambda: window.live_page.probe is None, 30)
    shot("live_detection")
    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
