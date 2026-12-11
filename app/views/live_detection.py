"""Live detection page: webcam selection, real-time detection, FPS and statistics."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QFrame, QGridLayout, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from app.app_context import AppContext, show_error
from app.views.image_detection import CONF_TIP, IOU_TIP
from app.widgets.charts import BarChart
from app.widgets.controls import Card, LabeledSlider, PageHeader, make_button, page_layout
from app.widgets.image_viewer import ImageViewer
from app.widgets.result_table import class_colors
from app.widgets.statistics_card import MetricTile
from app.workers.camera_worker import CameraProbeWorker, CameraWorker
from core.camera_manager import CameraDevice, with_friendly_names
from core.detection_manager import DetectionAccumulator, DetectionRecord
from core.errors import VisionLabError
from utils.file_handler import build_output_path, format_duration, save_image
from utils.logger import get_logger

logger = get_logger("live_page")


def _system_camera_names() -> list[str]:
    try:
        from PyQt6.QtMultimedia import QMediaDevices
        return [device.description() for device in QMediaDevices.videoInputs()]
    except Exception:  # Qt Multimedia unavailable: generic names are fine
        return []


class LiveDetectionPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker: CameraWorker | None = None
        self.probe: CameraProbeWorker | None = None
        self.last_frame: np.ndarray | None = None
        self._probed = False

        root = page_layout(self)
        header = PageHeader("Live detection", "Real-time object detection from your webcam.")
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(230)
        self.camera_combo.setToolTip("Camera to use")
        self.refresh_btn = make_button("", "refresh", None, "Search for cameras again")
        self.refresh_btn.setFixedWidth(42)
        self.start_btn = make_button("Start camera", "play", "primary", "Start the camera and detection")
        self.stop_btn = make_button("Stop", "stop", "danger", "Stop the camera")
        self.snapshot_btn = make_button("Snapshot", "download", None, "Save the current annotated frame")
        for w in (self.camera_combo, self.refresh_btn, self.start_btn, self.stop_btn, self.snapshot_btn):
            header.add_action(w)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(20)
        root.addLayout(body, 1)

        view_card = Card("Camera", margins=14)
        self.viewer = ImageViewer("Camera is off", "Choose a camera and press “Start camera”", icon_name="camera")
        view_card.body.addWidget(self.viewer, 1)
        body.addWidget(view_card, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(370)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_body = QWidget()
        right_body.setObjectName("ScrollBody")
        right = QVBoxLayout(right_body)
        right.setContentsMargins(0, 0, 6, 0)
        right.setSpacing(16)
        scroll.setWidget(right_body)

        stats_card = Card("Live statistics")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.fps_tile = MetricTile("FPS", "—", "Frames processed per second (capture + detection + drawing)")
        self.objects_tile = MetricTile("Objects", "0", "Objects in the current frame")
        self.latency_tile = MetricTile("Inference", "—", "Time the model needs per frame")
        self.time_tile = MetricTile("Session", "00:00", "How long the camera has been running")
        for i, tile in enumerate((self.fps_tile, self.objects_tile, self.latency_tile, self.time_tile)):
            grid.addWidget(tile, i // 2, i % 2)
        stats_card.body.addLayout(grid)
        right.addWidget(stats_card)

        settings_card = Card("Detection settings", "Changes apply instantly")
        self.conf_slider = LabeledSlider("Confidence threshold", ctx.settings.confidence, 0.01, 1.0, tooltip=CONF_TIP)
        self.iou_slider = LabeledSlider("IoU threshold", ctx.settings.iou, 0.05, 1.0, tooltip=IOU_TIP)
        settings_card.body.addWidget(self.conf_slider)
        settings_card.body.addWidget(self.iou_slider)
        right.addWidget(settings_card)

        chart_card = Card("Objects in view")
        self.chart = BarChart(auto_height=True, empty_text="Start the camera to see live counts")
        self.chart.set_data({})
        chart_card.body.addWidget(self.chart)
        right.addWidget(chart_card)
        right.addStretch(1)
        body.addWidget(scroll)

        self.refresh_btn.clicked.connect(self.probe_cameras)
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.snapshot_btn.clicked.connect(self.snapshot)
        self.conf_slider.valueChanged.connect(self._params_changed)
        self.iou_slider.valueChanged.connect(self._params_changed)
        ctx.settingsChanged.connect(self._sync_settings)
        ctx.themeChanged.connect(self.chart.render)
        self._synced_thresholds = (ctx.settings.confidence, ctx.settings.iou)
        self.camera_combo.addItem("Searching for cameras…", None)
        self._update_controls()

    # -- state ------------------------------------------------------------ #
    @property
    def running(self) -> bool:
        return self.worker is not None

    def _update_controls(self) -> None:
        probing = self.probe is not None
        has_camera = self.camera_combo.currentData() is not None
        self.camera_combo.setEnabled(not self.running and not probing)
        self.refresh_btn.setEnabled(not self.running and not probing)
        self.start_btn.setEnabled(has_camera and not self.running and not probing)
        self.stop_btn.setEnabled(self.running)
        self.snapshot_btn.setEnabled(self.running and self.last_frame is not None)

    def _sync_settings(self) -> None:
        s = self.ctx.settings
        if self._synced_thresholds != (s.confidence, s.iou):
            self._synced_thresholds = (s.confidence, s.iou)
            self.conf_slider.set_value(s.confidence)
            self.iou_slider.set_value(s.iou)

    def _params_changed(self, _value: float) -> None:
        if self.worker is not None:
            self.worker.set_params(self.conf_slider.value(), self.iou_slider.value())

    # -- camera discovery ---------------------------------------------------- #
    def showEvent(self, event) -> None:  # noqa: N802
        if not self._probed:
            self._probed = True
            self.probe_cameras()
        super().showEvent(event)

    def probe_cameras(self) -> None:
        if self.probe is not None or self.running:
            return
        self.camera_combo.clear()
        self.camera_combo.addItem("Searching for cameras…", None)
        self.probe = CameraProbeWorker()
        self.probe.found.connect(self._on_cameras)
        self.probe.finished.connect(self._probe_finished)
        self.probe.start()
        self._update_controls()

    def _on_cameras(self, cameras: list[CameraDevice]) -> None:
        cameras = with_friendly_names(cameras, _system_camera_names())
        self.camera_combo.clear()
        for cam in cameras:
            self.camera_combo.addItem(cam.name, cam.index)
        if not cameras:
            # Still allow a manual attempt: the probe can miss cameras that are busy.
            self.camera_combo.addItem("No camera detected · try default (0)", 0)
            self.viewer.set_empty_text("No camera detected",
                                       "Connect a webcam and press the refresh button, or try the default camera.")

    def _probe_finished(self) -> None:
        if self.probe is not None:
            self.probe.deleteLater()
            self.probe = None
        self._update_controls()

    # -- running ---------------------------------------------------------- #
    def start_camera(self) -> None:
        index = self.camera_combo.currentData()
        if index is None or self.running:
            return
        self.last_frame = None
        worker = CameraWorker(self.ctx.manager, int(index), self.conf_slider.value(), self.iou_slider.value())
        worker.status.connect(self._on_status)
        worker.started_ok.connect(self._on_camera_started)
        worker.frameAvailable.connect(self._show_frame)
        worker.stats.connect(self._on_stats)
        worker.failed.connect(self._on_failed)
        worker.finishedOk.connect(self._on_session_end)
        worker.finished.connect(self._worker_finished)
        self.worker = worker
        self.viewer.set_loading(True, "Preparing…")
        worker.start()
        self._update_controls()

    # Worker signals go to bound methods (not lambdas) so Qt drops them if the page is destroyed.
    def _on_status(self, text: str) -> None:
        self.viewer.set_loading(True, text)

    def _on_camera_started(self, width: int, height: int) -> None:
        self.viewer.set_loading(True, f"Camera ready ({width}×{height})…")

    def _on_failed(self, title: str, message: str) -> None:
        show_error(self, title, message)

    def stop_camera(self) -> None:
        if self.worker is not None:
            self.stop_btn.setEnabled(False)
            self.worker.stop()

    def _show_frame(self) -> None:
        if self.worker is None:
            return
        frame = self.worker.frames.take()
        if frame is not None:
            if self.last_frame is None:
                self.viewer.set_loading(False)
                self.last_frame = frame
                self._update_controls()
            self.last_frame = frame
            self.viewer.set_frame(frame)

    def _on_stats(self, s: dict) -> None:
        self.fps_tile.set_value(f"{s['fps']:.1f}")
        self.objects_tile.set_value(str(s["objects"]))
        self.latency_tile.set_value(f"{s['inference_ms']:.0f} ms")
        self.time_tile.set_value(format_duration(s["elapsed_s"]))
        self.chart.set_data(s["counts"], class_colors(s["class_ids"]))

    def _on_session_end(self, summary: dict) -> None:
        stats: DetectionAccumulator = summary["stats"]
        if stats.frames == 0:
            return
        name = self.camera_combo.currentText() or f"Camera {summary['camera_index']}"
        self.ctx.add_record(DetectionRecord(
            source_type="live", source_name=name, objects=stats.estimated_objects,
            counts_by_class=stats.peaks_sorted, total_detections=stats.total_detections, frames=stats.frames,
            processing_ms=round(stats.avg_inference_ms, 1), duration_s=round(summary["duration_s"], 1),
            model=self.ctx.settings.model_name))

    def _worker_finished(self) -> None:
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.viewer.set_loading(False)
        self.viewer.clear()
        self.viewer.set_empty_text("Camera is off", "Choose a camera and press “Start camera”")
        self.last_frame = None
        self.fps_tile.set_value("—")
        self.objects_tile.set_value("0")
        self._update_controls()

    def snapshot(self) -> None:
        if self.last_frame is None:
            return
        try:
            path = save_image(self.last_frame, build_output_path(self.ctx.export_dir, "live_snapshot", "", ".jpg"))
        except VisionLabError as exc:
            show_error(self, exc.title, exc.message)
            return
        self.ctx.notify.emit("success", "Snapshot saved", str(path))

    # -- lifecycle -------------------------------------------------------- #
    def hideEvent(self, event) -> None:  # noqa: N802
        if not event.spontaneous() and self.running:
            self.stop_camera()  # release the webcam when leaving the page
            self.ctx.notify.emit("info", "Camera stopped", "The camera is released when you leave Live Detection.")
        super().hideEvent(event)

    def shutdown(self) -> None:
        if self.probe is not None:
            self.probe.wait(5000)
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
