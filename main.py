"""VisionLab – Object Detection Studio.

Entry point: checks dependencies, sets up logging, applies the theme and opens the
main window. Run with ``python main.py``.
"""

from __future__ import annotations

import importlib.util
import sys
import traceback

REQUIRED_PACKAGES = {
    "PyQt6": "PyQt6",
    "cv2": "opencv-python",
    "numpy": "numpy",
    "ultralytics": "ultralytics",
    "matplotlib": "matplotlib",
    "PIL": "Pillow",
}


def missing_dependencies() -> list[str]:
    """Pip names of required packages that are not installed (checked without importing them)."""
    return [pip for module, pip in REQUIRED_PACKAGES.items() if importlib.util.find_spec(module) is None]


def report_missing(missing: list[str]) -> None:
    message = ("VisionLab cannot start because these packages are missing:\n  "
               + "\n  ".join(missing)
               + "\n\nInstall them with:\n  pip install -r requirements.txt")
    print(message, file=sys.stderr)
    if "PyQt6" not in missing:
        from PyQt6.QtWidgets import QApplication, QMessageBox
        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "Missing dependencies", message)
        del app


def prepare_frozen_runtime() -> None:
    """Fixes needed when running as the packaged, windowed desktop app."""
    import os

    # A windowed executable has no console: sys.stdout/stderr are None, and any library
    # that prints (Ultralytics logs, download progress bars) would crash.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
    if sys.platform == "win32":
        try:  # own taskbar group and icon instead of "Python"
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionLab.ObjectDetectionStudio")
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    prepare_frozen_runtime()
    missing = missing_dependencies()
    if missing:
        report_missing(missing)
        return 1

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFont, QIcon
    from PyQt6.QtWidgets import QApplication, QMessageBox

    from app.app_context import AppContext
    from app.main_window import MainWindow
    from app.widgets.icons import pixmap
    from core.detection_manager import DetectionManager
    from utils.config import APP_NAME, get_paths
    from utils.file_handler import clear_directory
    from utils.logger import get_logger, log_file_path, setup_logging

    paths = get_paths().ensure()
    setup_logging(paths.logs_dir)
    logger = get_logger("main")
    logger.info("Starting %s", APP_NAME)
    clear_directory(paths.cache_dir)  # unexported processed videos from a previous session

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    font = QFont()
    font.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", "Arial"])
    font.setPointSizeF(10)
    app.setFont(font)

    def excepthook(exc_type, exc, tb) -> None:
        """Log unexpected errors and tell the user instead of crashing silently."""
        logger.critical("Unhandled exception:\n%s", "".join(traceback.format_exception(exc_type, exc, tb)))
        QMessageBox.critical(None, "Unexpected error",
                             f"An unexpected error occurred:\n{exc}\n\nDetails were written to:\n{log_file_path()}")

    sys.excepthook = excepthook

    manager = DetectionManager(paths)
    ctx = AppContext(manager)
    ctx.apply_theme()
    app.setWindowIcon(QIcon(pixmap("logo", "#E0584B", 64)))

    window = MainWindow(ctx)
    window.show()
    ctx.preload_model()  # load/download weights in the background
    code = app.exec()
    logger.info("Exited with code %s", code)
    return code


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # required by PyInstaller if any library spawns processes
    sys.exit(main())
