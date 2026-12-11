"""Settings: model, thresholds, drawing options, device, theme and export folder."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QSpinBox, QVBoxLayout, QWidget)

from app.app_context import AppContext, show_error
from app.styles import THEMES
from app.views.common import open_path, populate_model_combo
from app.views.image_detection import CONF_TIP, IOU_TIP
from app.widgets.controls import Card, LabeledSlider, PageHeader, make_button, page_layout
from app.workers.image_worker import ModelLoaderWorker
from utils.config import AppSettings, model_description
from core.errors import VisionLabError
from utils.file_handler import ensure_directory


class SettingsPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.loader: ModelLoaderWorker | None = None
        self._loading_ui = False
        self._custom_models: list[str] = list(ctx.settings.custom_models)

        root = page_layout(self, scrollable=True)
        header = PageHeader("Settings", "Configure the detection model, thresholds, hardware and appearance.")
        self.reset_btn = make_button("Reset to defaults", "refresh", None, "Restore the default settings")
        self.save_btn = make_button("Save changes", "check", "primary", "Save and apply the settings")
        header.add_action(self.reset_btn)
        header.add_action(self.save_btn)
        root.addWidget(header)

        grid = QGridLayout()
        grid.setSpacing(16)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)

        # -- model ----------------------------------------------------------- #
        model_card = Card("Detection model", "Pretrained on the COCO dataset (80 object classes)")
        self.model_combo = QComboBox()
        self.model_combo.setToolTip("Larger models are more accurate but slower")
        self.model_desc = QLabel()
        self.model_desc.setObjectName("Muted")
        self.model_desc.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.model_combo, 1)
        self.add_model_btn = make_button("Add custom…", "upload", None, "Use your own YOLO detection weights (.pt)")
        row.addWidget(self.add_model_btn)
        model_card.body.addLayout(row)
        model_card.body.addWidget(self.model_desc)
        self.auto_download = QCheckBox("Download model weights automatically when missing")
        self.auto_download.setToolTip("Weights are downloaded once from the official Ultralytics release page")
        model_card.body.addWidget(self.auto_download)
        load_row = QHBoxLayout()
        self.load_btn = make_button("Load model now", "cpu", None,
                                    "Download (if needed) and load the saved model so the first detection is fast")
        self.model_status = QLabel()
        self.model_status.setObjectName("Muted")
        self.model_status.setWordWrap(True)
        load_row.addWidget(self.load_btn)
        load_row.addWidget(self.model_status, 1)
        model_card.body.addLayout(load_row)
        grid.addWidget(model_card, 0, 0)

        # -- thresholds ------------------------------------------------------------ #
        params = Card("Detection parameters", "Defaults used by the image, video and live pages")
        self.conf_slider = LabeledSlider("Confidence threshold", 0.25, 0.01, 1.0, tooltip=CONF_TIP)
        self.iou_slider = LabeledSlider("IoU threshold", 0.45, 0.05, 1.0, tooltip=IOU_TIP)
        params.body.addWidget(self.conf_slider)
        params.body.addWidget(self.iou_slider)
        grid.addWidget(params, 0, 1)

        # -- drawing ----------------------------------------------------------------- #
        drawing = Card("Annotations", "How bounding boxes are drawn")
        thick_row = QHBoxLayout()
        thick_row.addWidget(QLabel("Box thickness"))
        thick_row.addStretch(1)
        self.thickness = QSpinBox()
        self.thickness.setRange(1, 8)
        self.thickness.setSuffix(" px")
        self.thickness.setFixedWidth(90)
        self.thickness.setToolTip("Line width of bounding boxes (scaled up for large images)")
        thick_row.addWidget(self.thickness)
        drawing.body.addLayout(thick_row)
        self.show_labels = QCheckBox("Show class labels")
        self.show_conf = QCheckBox("Show confidence scores in labels")
        drawing.body.addWidget(self.show_labels)
        drawing.body.addWidget(self.show_conf)
        self.show_labels.toggled.connect(self.show_conf.setEnabled)
        grid.addWidget(drawing, 1, 0)

        # -- device ------------------------------------------------------------------ #
        device = Card("Hardware", "Where the model runs")
        self.device_combo = QComboBox()
        self.device_combo.setToolTip("Auto uses an NVIDIA GPU when PyTorch can access one, otherwise the CPU")
        self.gpu_info = QLabel()
        self.gpu_info.setObjectName("Muted")
        self.gpu_info.setWordWrap(True)
        device.body.addWidget(QLabel("Detection device"))
        device.body.addWidget(self.device_combo)
        device.body.addWidget(self.gpu_info)
        grid.addWidget(device, 1, 1)

        # -- appearance ------------------------------------------------------------- #
        appearance = Card("Appearance")
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(THEMES))
        self.theme_combo.setToolTip("Colour theme of the application")
        appearance.body.addWidget(QLabel("Theme"))
        appearance.body.addWidget(self.theme_combo)
        grid.addWidget(appearance, 2, 0)

        # -- export -------------------------------------------------------------------- #
        export = Card("Export", "Default folder for exported images, videos and snapshots")
        path_row = QHBoxLayout()
        self.export_edit = QLineEdit()
        # A short placeholder (the full default path, with the user name, goes in the tooltip).
        self.export_edit.setPlaceholderText("Default · the outputs folder inside VisionLab")
        self.export_edit.setToolTip(f"Leave empty to use {ctx.manager.paths.outputs_dir}")
        self.export_edit.setToolTip("Leave empty to use the project's outputs folder")
        browse = make_button("Browse…", "folder", None, "Choose the export folder")
        open_btn = make_button("", "external", None, "Open the export folder")
        open_btn.setFixedWidth(42)
        path_row.addWidget(self.export_edit, 1)
        path_row.addWidget(browse)
        path_row.addWidget(open_btn)
        export.body.addLayout(path_row)
        grid.addWidget(export, 2, 1)

        # Cards in a row share a height; push spare space below the content.
        for card in (model_card, params, drawing, device, appearance, export):
            card.body.addStretch(1)

        self.dirty_label = QLabel("")
        self.dirty_label.setObjectName("Muted")
        root.addWidget(self.dirty_label)
        root.addStretch(1)

        # -- wiring ------------------------------------------------------------------ #
        self.save_btn.clicked.connect(self.save)
        self.reset_btn.clicked.connect(self.reset)
        self.load_btn.clicked.connect(self.load_model)
        self.add_model_btn.clicked.connect(self.add_custom_model)
        browse.clicked.connect(self.browse_export)
        open_btn.clicked.connect(self.open_export)
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        for signal in (self.conf_slider.valueChanged, self.iou_slider.valueChanged, self.thickness.valueChanged,
                       self.show_labels.toggled, self.show_conf.toggled, self.auto_download.toggled,
                       self.device_combo.currentIndexChanged, self.theme_combo.currentIndexChanged,
                       self.export_edit.textChanged):
            signal.connect(self._mark_dirty)
        ctx.settingsChanged.connect(self.load_from_settings)
        ctx.modelStatusChanged.connect(self._refresh_model_status)
        ctx.devicesChanged.connect(self._on_devices_changed)
        self.load_from_settings()

    # -- form <-> settings ----------------------------------------------------- #
    def _on_devices_changed(self) -> None:
        self._populate_devices()

    def _populate_devices(self, current: str | None = None) -> None:
        current = current or self.device_combo.currentData() or self.ctx.settings.device
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        devices = self.ctx.devices or [("auto", "Auto (GPU if available)"), ("cpu", "CPU")]
        for dev, label in devices:
            self.device_combo.addItem(label, dev)
        if self.device_combo.findData(current) < 0:  # e.g. saved GPU no longer present
            self.device_combo.addItem(f"{current} (not available)", current)
        self.device_combo.setCurrentIndex(self.device_combo.findData(current))
        self.device_combo.blockSignals(False)
        if self.ctx.devices is None:
            self.gpu_info.setText("Checking available hardware…")
        elif self.ctx.gpu_labels:
            self.gpu_info.setText(f"GPU available: {', '.join(self.ctx.gpu_labels)}")
        else:
            self.gpu_info.setText("No CUDA GPU is available to PyTorch, so detection runs on the CPU. To use an "
                                  "NVIDIA GPU, install a CUDA build of PyTorch (see README).")

    def load_from_settings(self) -> None:
        s = self.ctx.settings
        self._loading_ui = True
        self._custom_models = list(s.custom_models)
        populate_model_combo(self.model_combo, s.model_name, self._custom_models)
        self.model_desc.setText(model_description(s.model_name))
        self.auto_download.setChecked(s.auto_download)
        self.conf_slider.set_value(s.confidence)
        self.iou_slider.set_value(s.iou)
        self.thickness.setValue(s.box_thickness)
        self.show_labels.setChecked(s.show_labels)
        self.show_conf.setChecked(s.show_confidence)
        self.show_conf.setEnabled(s.show_labels)
        self._populate_devices(s.device)
        self.theme_combo.setCurrentText(s.theme if s.theme in THEMES else next(iter(THEMES)))
        self.export_edit.setText(s.export_dir)
        self._loading_ui = False
        self.dirty_label.setText("")
        self._refresh_model_status()

    def form_settings(self) -> AppSettings:
        return AppSettings(
            model_name=self.model_combo.currentData() or self.ctx.settings.model_name,
            custom_models=list(self._custom_models),
            confidence=self.conf_slider.value(),
            iou=self.iou_slider.value(),
            device=self.device_combo.currentData() or "auto",
            theme=self.theme_combo.currentText(),
            export_dir=self.export_edit.text().strip(),
            box_thickness=self.thickness.value(),
            show_labels=self.show_labels.isChecked(),
            show_confidence=self.show_conf.isChecked(),
            auto_download=self.auto_download.isChecked(),
        ).validated()

    def _mark_dirty(self, *_args) -> None:
        if not self._loading_ui:
            self.dirty_label.setText("You have unsaved changes.")

    def _model_changed(self, index: int) -> None:
        model = self.model_combo.itemData(index)
        if model:
            self.model_desc.setText(model_description(model))
        self._mark_dirty()

    def _refresh_model_status(self, *_args) -> None:
        self.model_status.setText(f"{self.ctx.model_display_name}: {self.ctx.model_message}")
        self.load_btn.setEnabled(self.ctx.model_state != "loading")

    # -- actions ------------------------------------------------------------------- #
    def save(self) -> None:
        settings = self.form_settings()
        if settings.export_dir:
            try:
                ensure_directory(Path(settings.export_dir))
            except VisionLabError as exc:
                show_error(self, "Invalid export folder", exc.message)
                return
        self.ctx.save_settings(settings)
        self.ctx.notify.emit("success", "Settings saved", "Your changes have been applied.")

    def reset(self) -> None:
        defaults = AppSettings()
        defaults.custom_models = list(self._custom_models)  # keep user-added models available
        self.ctx.save_settings(defaults)
        self.ctx.notify.emit("success", "Settings reset", "Default settings restored.")

    def load_model(self) -> None:
        if self.dirty_label.text():
            self.save()
        self.ctx.preload_model()

    def add_custom_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO weights", str(self.ctx.manager.paths.models_dir),
                                              "PyTorch weights (*.pt)")
        if not path:
            return
        if path not in self._custom_models and not self._confirm_trusted_weights(path):
            return
        if path not in self._custom_models:
            self._custom_models.append(path)
        populate_model_combo(self.model_combo, path, self._custom_models)
        self.model_desc.setText(model_description(path))
        self._mark_dirty()

    def _confirm_trusted_weights(self, path: str) -> bool:
        """.pt files are Python pickles: loading one can run arbitrary code on this computer."""
        answer = QMessageBox.warning(
            self, "Only use weights you trust",
            f"“{Path(path).name}” will be loaded with PyTorch. A .pt file can contain code that runs on "
            "your computer when it is loaded, so only add weights you trained yourself or downloaded from "
            "a source you trust.\n\nAdd this model?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Yes

    def browse_export(self) -> None:
        start = self.export_edit.text() or str(self.ctx.export_dir)
        folder = QFileDialog.getExistingDirectory(self, "Choose export folder", start)
        if folder:
            self.export_edit.setText(folder)

    def open_export(self) -> None:
        folder = Path(self.export_edit.text().strip() or self.ctx.manager.paths.outputs_dir)
        folder.mkdir(parents=True, exist_ok=True)
        open_path(folder)
