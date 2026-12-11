"""Qt-side application state shared by all pages.

Wraps :class:`core.detection_manager.DetectionManager` and exposes changes as Qt
signals so every page stays in sync (settings, history, theme, model status).
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from app import styles
from app.widgets.icons import refresh_icons
from app.workers.image_worker import ModelLoaderWorker
from core.detection_manager import DetectionManager, DetectionRecord
from utils.config import AppSettings, model_display_name
from utils.logger import get_logger

logger = get_logger("context")


class AppContext(QObject):
    settingsChanged = pyqtSignal()
    historyChanged = pyqtSignal()
    themeChanged = pyqtSignal()
    modelStatusChanged = pyqtSignal(str, str)  # state, message
    notify = pyqtSignal(str, str, str)  # kind, title, message (shown as a toast)
    devicesChanged = pyqtSignal()

    def __init__(self, manager: DetectionManager, parent: QObject | None = None):
        super().__init__(parent)
        self.manager = manager
        self.model_state = "idle"
        self.model_message = "Loads on first use"
        self._loader: ModelLoaderWorker | None = None
        #: [(device_id, label)]; None until probed in the background at startup.
        self.devices: list[tuple[str, str]] | None = None
        # The manager may report from worker threads; emitting a signal is thread-safe
        # and Qt delivers it to the GUI thread.
        manager.add_status_listener(lambda state, msg: self._status_from_any_thread.emit(state, msg))
        self._status_from_any_thread.connect(self._on_model_status)

    _status_from_any_thread = pyqtSignal(str, str)

    # -- settings --------------------------------------------------------- #
    @property
    def settings(self) -> AppSettings:
        return self.manager.settings

    @property
    def export_dir(self) -> Path:
        return self.manager.export_dir

    def save_settings(self, settings: AppSettings) -> None:
        old_theme = self.manager.settings.theme
        self.manager.save_settings(settings)
        if self.manager.settings.theme != old_theme:
            self.apply_theme()
        self.settingsChanged.emit()

    def set_model(self, model_name: str) -> None:
        """Switch model from any page (persists the choice)."""
        if model_name == self.settings.model_name:
            return
        s = AppSettings.from_dict(self.settings.to_dict())
        s.model_name = model_name
        self.save_settings(s)

    def apply_theme(self) -> None:
        styles.set_theme(self.settings.theme)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(styles.build_stylesheet(styles.theme()))
        refresh_icons()
        self.themeChanged.emit()

    # -- history ---------------------------------------------------------- #
    def add_record(self, record: DetectionRecord) -> DetectionRecord:
        try:
            self.manager.history.add(record)
        except OSError as exc:
            logger.exception("Could not save history")
            self.notify.emit("warning", "History not saved", f"The detection history could not be saved: {exc}")
        self.historyChanged.emit()
        return record

    def upsert_record(self, record: DetectionRecord) -> DetectionRecord:
        """Update the record if it is already in the history, otherwise add it."""
        try:
            if self.manager.history.replace(record):
                self.historyChanged.emit()
                return record
        except OSError:
            logger.exception("Could not save history")
        return self.add_record(record)

    def set_record_output(self, record_id: str | None, path: str) -> None:
        if record_id:
            self.manager.history.set_output_path(record_id, path)
            self.historyChanged.emit()

    def clear_history(self) -> None:
        self.manager.history.clear()
        self.historyChanged.emit()

    # -- model ------------------------------------------------------------ #
    @property
    def model_display_name(self) -> str:
        return model_display_name(self.settings.model_name)

    def preload_model(self) -> None:
        """Load the model in the background so the first detection is fast."""
        if self._loader is not None and self._loader.isRunning():
            return
        self._loader = ModelLoaderWorker(self.manager)
        self._loader.failed.connect(lambda title, msg: self.notify.emit("error", title, msg))
        self._loader.devicesFound.connect(self._on_devices)
        self._loader.finished.connect(self._loader_finished)
        self._loader.start()

    def _on_devices(self, devices: list) -> None:
        self.devices = devices
        self.devicesChanged.emit()

    @property
    def gpu_labels(self) -> list[str]:
        return [label for dev, label in (self.devices or []) if dev.startswith("cuda")]

    def device_label(self, device: str) -> str:
        return dict(self.devices or [("auto", "Auto (GPU if available)"), ("cpu", "CPU")]).get(device, device)

    def _loader_finished(self) -> None:
        if self._loader is not None:
            self._loader.deleteLater()
            self._loader = None

    def _on_model_status(self, state: str, message: str) -> None:
        self.model_state = state
        detector = self.manager.detector
        if state == "ready" and detector is not None:
            device = "GPU" if detector.device.startswith("cuda") else "CPU"
            self.model_message = f"Ready · {device}"
            if message:  # device fallback warning
                self.notify.emit("warning", "Running on CPU", message)
        elif state == "loading":
            self.model_message = "Loading…"
        elif state == "error":
            self.model_message = "Failed to load"
        else:
            self.model_message = "Loads on first use"
        self.modelStatusChanged.emit(self.model_state, self.model_message)

    def shutdown(self) -> None:
        if self._loader is not None and self._loader.isRunning():
            self._loader.wait(5000)


def show_error(parent: QWidget | None, title: str, message: str) -> None:
    """Modal error dialog with a friendly message."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.PlainText)  # messages contain file names: never render them as HTML
    box.setText(title)
    box.setInformativeText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.exec()
