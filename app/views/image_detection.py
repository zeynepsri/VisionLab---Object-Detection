"""Image detection page: upload, detect, inspect results and export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QScrollArea, QFrame,
                             QVBoxLayout, QWidget)

from app.app_context import AppContext, show_error
from app.views.common import populate_model_combo
from app.widgets.controls import (Card, Kicker, LabeledSlider, PageHeader, SegmentedControl, make_button,
                                  page_layout)
from app.widgets.image_viewer import ImageViewer
from app.widgets.result_table import ResultsPanel
from app.workers.image_worker import ImageDetectionWorker
from core.detection_manager import DetectionRecord
from core.detector import DetectionResult
from core.errors import VisionLabError, to_user_error
from core.image_processor import image_metadata, load_image
from utils.config import model_description
from utils.file_handler import IMAGE_EXTENSIONS, human_size, image_dialog_filter, safe_stem, save_image, unique_path
from utils.logger import get_logger

logger = get_logger("image_page")

CONF_TIP = ("Minimum confidence (0–1) for an object to be shown. Higher values show fewer, more "
            "certain detections; lower values find more objects but may include mistakes.")
IOU_TIP = ("Overlap threshold used to merge duplicate boxes (non-maximum suppression). Lower values "
           "remove more overlapping boxes.")


class ImageDetectionPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.image: np.ndarray | None = None
        self.image_path: Path | None = None
        self.annotated: np.ndarray | None = None
        self.result: DetectionResult | None = None
        self.record: DetectionRecord | None = None
        self.worker: ImageDetectionWorker | None = None
        self._rerun = False
        self._synced_thresholds: tuple[float, float] | None = None

        root = page_layout(self)
        header = PageHeader("Image detection", "")
        self.browse_btn = make_button("Open", "upload", None, "Choose an image file (Ctrl+O)")
        self.detect_btn = make_button("Detect", "zap", "primary", "Run object detection (Ctrl+D)")
        self.export_btn = make_button("Export", "download", None, "Save the annotated image (Ctrl+S)")
        for b in (self.browse_btn, self.detect_btn, self.export_btn):
            header.add_action(b)
        self.file_label = header.meta
        self.file_label.setText("no image loaded")
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)

        # -- left: viewer --------------------------------------------------- #
        left = QVBoxLayout()
        left.setSpacing(10)
        toolbar = QHBoxLayout()
        self.view_mode = SegmentedControl(["original", "result", "split"])
        self.view_mode.setToolTip("Show the original image, the detection result, or both side by side")
        toolbar.addWidget(self.view_mode)
        toolbar.addStretch(1)
        self.clear_btn = make_button("Clear", "x", "ghost", "Remove the current image")
        toolbar.addWidget(self.clear_btn)
        left.addLayout(toolbar)

        previews = QHBoxLayout()
        previews.setSpacing(12)
        self.original_view = ImageViewer(
            "Drop an image here", "or click to browse · JPG, PNG, BMP, WEBP, TIFF",
            icon_name="upload", accepted_extensions=IMAGE_EXTENSIONS)
        self.original_view.setToolTip("Drag and drop an image here, or click to browse")
        self.result_view = ImageViewer("No results yet", "Load an image and press “Detect”", icon_name="zap")
        previews.addWidget(self.original_view, 1)
        previews.addWidget(self.result_view, 1)
        left.addLayout(previews, 1)

        command = QFrame()
        command.setObjectName("CommandBar")
        command_row = QHBoxLayout(command)
        command_row.setContentsMargins(14, 9, 14, 9)
        self.command_label = QLabel("> waiting for an image")
        self.command_label.setObjectName("MonoMuted")
        self.command_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        command_row.addWidget(self.command_label, 1)
        left.addWidget(command)
        body.addLayout(left, 1)

        # -- right: read-out + parameters ------------------------------------ #
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setFixedWidth(372)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_body = QWidget()
        right_body.setObjectName("ScrollBody")
        right = QVBoxLayout(right_body)
        right.setContentsMargins(0, 0, 6, 0)
        right.setSpacing(14)
        right_scroll.setWidget(right_body)

        results_card = Card(margins=16)
        results_card.body.addWidget(Kicker("readout"))
        self.results = ResultsPanel()
        results_card.body.addWidget(self.results)
        right.addWidget(results_card, 1)

        settings_card = Card(margins=16)
        settings_card.body.addWidget(Kicker("parameters"))
        self.model_combo = QComboBox()
        self.model_combo.setToolTip("YOLO model used for detection. Larger models are more accurate but slower.")
        self.model_desc = QLabel()
        self.model_desc.setObjectName("Dim")
        self.model_desc.setWordWrap(True)
        settings_card.body.addWidget(QLabel("Model"))
        settings_card.body.addWidget(self.model_combo)
        settings_card.body.addWidget(self.model_desc)
        self.conf_slider = LabeledSlider("Confidence", ctx.settings.confidence, 0.01, 1.0, tooltip=CONF_TIP)
        self.iou_slider = LabeledSlider("IoU", ctx.settings.iou, 0.05, 1.0, tooltip=IOU_TIP)
        settings_card.body.addWidget(self.conf_slider)
        settings_card.body.addWidget(self.iou_slider)
        right.addWidget(settings_card)
        body.addWidget(right_scroll)

        # -- wiring ----------------------------------------------------------- #
        self.browse_btn.clicked.connect(self.browse)
        self.original_view.clicked.connect(self.browse)
        self.original_view.fileDropped.connect(self.load_path)
        self.detect_btn.clicked.connect(self.detect)
        self.export_btn.clicked.connect(self.export)
        self.clear_btn.clicked.connect(self.clear)
        self.model_combo.currentIndexChanged.connect(self._model_selected)
        self.view_mode.changed.connect(self._apply_view_mode)
        self._redetect_timer = QTimer(self, singleShot=True, interval=350)
        self._redetect_timer.timeout.connect(self._auto_redetect)
        self.conf_slider.valueChanged.connect(lambda _: self._schedule_redetect())
        self.iou_slider.valueChanged.connect(lambda _: self._schedule_redetect())
        ctx.settingsChanged.connect(self._sync_settings)
        ctx.themeChanged.connect(self.results.refresh_theme)
        for keys, slot in (("Ctrl+O", self.browse), ("Ctrl+D", self.detect), ("Ctrl+S", self.export)):
            QShortcut(QKeySequence(keys), self, activated=slot)

        self._sync_settings()
        self._update_buttons()
        self._apply_view_mode(0)

    # -- state ------------------------------------------------------------ #
    @property
    def busy(self) -> bool:
        return self.worker is not None

    def _update_buttons(self) -> None:
        has_image = self.image is not None
        self.detect_btn.setEnabled(has_image and not self.busy)
        self.export_btn.setEnabled(self.annotated is not None and not self.busy)
        self.clear_btn.setEnabled(has_image and not self.busy)
        self.browse_btn.setEnabled(not self.busy)
        self.model_combo.setEnabled(not self.busy)

    def _set_view(self, index: int) -> None:
        self.view_mode.set_current(index)
        self._apply_view_mode(index)

    def _apply_view_mode(self, index: int) -> None:
        self.original_view.setVisible(index in (0, 2))
        self.result_view.setVisible(index in (1, 2))

    def _sync_settings(self) -> None:
        s = self.ctx.settings
        populate_model_combo(self.model_combo, s.model_name, s.custom_models)
        self.model_desc.setText(model_description(s.model_name))
        # The sliders are page-local; they only follow Settings when the saved defaults change.
        if self._synced_thresholds != (s.confidence, s.iou):
            self._synced_thresholds = (s.confidence, s.iou)
            for slider, value in ((self.conf_slider, s.confidence), (self.iou_slider, s.iou)):
                slider.blockSignals(True)
                slider.set_value(value)
                slider.blockSignals(False)

    def _model_selected(self, index: int) -> None:
        model = self.model_combo.itemData(index)
        if model:
            self.model_desc.setText(model_description(model))
            self.ctx.set_model(model)

    # -- actions ---------------------------------------------------------- #
    def browse(self) -> None:
        if self.busy:
            return
        start = str(self.image_path.parent) if self.image_path else str(Path.home() / "Pictures")
        path, _ = QFileDialog.getOpenFileName(self, "Select an image", start, image_dialog_filter())
        if path:
            self.load_path(path)

    def load_path(self, path: str) -> None:
        if self.busy:
            return
        try:
            image = load_image(path)
        except VisionLabError as exc:
            show_error(self, exc.title, exc.message)
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Loading %s failed", path)
            show_error(self, *to_user_error(exc))
            return
        self.image, self.image_path = image, Path(path)
        self.annotated, self.result, self.record = None, None, None
        self.original_view.set_frame(image)
        self.result_view.clear()
        self.result_view.set_empty_text("Ready to detect", "Press “Detect” to analyse this image")
        self.results.set_result(None)
        meta = image_metadata(path, image)
        self.file_label.setText(f"{meta['name']} · {meta['width']}×{meta['height']} · "
                                f"{meta['format']} · {human_size(meta['size_bytes'])}")
        self.file_label.setToolTip(str(path))
        self.command_label.setText(f"> load {meta['name']}  ok · press Detect (Ctrl+D)")
        self._set_view(0)
        self._update_buttons()

    def clear(self) -> None:
        if self.busy:
            return
        self.image = self.image_path = self.annotated = self.result = self.record = None
        self.original_view.clear()
        self.result_view.clear()
        self.result_view.set_empty_text("No results yet", "Load an image and press “Detect”")
        self.results.set_result(None)
        self.file_label.setText("no image loaded")
        self.file_label.setToolTip("")
        self.command_label.setText("> waiting for an image")
        self._set_view(0)
        self._update_buttons()

    def detect(self) -> None:
        if self.image is None:
            return
        if self.busy:
            self._rerun = True  # run again with the newest thresholds once this one finishes
            return
        self.worker = ImageDetectionWorker(self.ctx.manager, self.image, self.conf_slider.value(),
                                           self.iou_slider.value())
        self.worker.status.connect(self._on_status)
        self.worker.finishedOk.connect(self._on_result)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self.result_view.set_loading(True, "Preparing…")
        if self.view_mode.current() == 0:
            self._set_view(1)
        self.command_label.setText(f"> {self._command()}  running…")
        self.worker.start()
        self._update_buttons()

    def _on_status(self, text: str) -> None:
        self.result_view.set_loading(True, text)

    def _schedule_redetect(self) -> None:
        if self.result is not None:
            self._redetect_timer.start()

    def _auto_redetect(self) -> None:
        if self.result is not None:
            self.detect()

    def _on_result(self, result: DetectionResult, annotated: np.ndarray) -> None:
        self.result, self.annotated = result, annotated
        self.result_view.set_frame(annotated)
        self.results.set_result(result)
        self.command_label.setText(f"> {self._command()}  ok · {result.total} obj · {result.inference_ms:.0f} ms")
        if self.image_path is None:
            return
        record = DetectionRecord(
            source_type="image", source_name=self.image_path.name, objects=result.total,
            counts_by_class=result.counts_by_class, total_detections=result.total, frames=1,
            processing_ms=round(result.inference_ms, 1), model=result.model_name)
        if self.record is not None:  # re-detection of the same image updates its history entry
            record.id, record.timestamp, record.output_path = self.record.id, self.record.timestamp, self.record.output_path
        self.record = self.ctx.upsert_record(record)

    def _command(self) -> str:
        name = self.image_path.name if self.image_path else "image"
        return f"detect {name} --conf {self.conf_slider.value():.2f} --iou {self.iou_slider.value():.2f}"

    def _on_failed(self, title: str, message: str) -> None:
        self._rerun = False
        self.command_label.setText(f"> {self._command()}  failed · {title}")
        show_error(self, title, message)

    def _on_worker_finished(self) -> None:
        self.result_view.set_loading(False)
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = None
        self._update_buttons()
        if self._rerun:
            self._rerun = False
            self.detect()

    def export(self) -> None:
        if self.annotated is None or self.image_path is None or self.busy:
            return
        export_dir = self.ctx.export_dir
        suggested = unique_path(export_dir / f"{safe_stem(self.image_path.name)}_detected.jpg")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export annotated image", str(suggested),
            "JPEG image (*.jpg *.jpeg);;PNG image (*.png);;WebP image (*.webp);;Bitmap (*.bmp)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".jpg"
        try:
            saved = save_image(self.annotated, path)
        except VisionLabError as exc:
            show_error(self, exc.title, exc.message)
            return
        if self.record is not None:
            self.ctx.set_record_output(self.record.id, str(saved))
        self.ctx.notify.emit("success", "Image exported", str(saved))

    def shutdown(self) -> None:
        self._redetect_timer.stop()
        self._rerun = False  # no new work once the window is closing
        if self.worker is not None:
            self.worker.wait(10000)
