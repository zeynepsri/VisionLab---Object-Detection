"""Detection history: filterable table of every processed image, video and live session."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QStackedWidget,
                             QTableWidget, QTableWidgetItem, QWidget)

from app.app_context import AppContext, show_error
from app.views.common import is_openable_output, open_path, reveal_folder
from app.widgets.controls import Card, PageHeader, SegmentedControl, make_button, page_layout
from app.widgets.icons import icon
from app.widgets.statistics_card import MetricTile
from core.detection_manager import DetectionRecord
from utils.config import model_display_name
from utils.file_handler import format_duration

FILTERS = (None, "image", "video", "live")
TYPE_LABELS = {"image": "Image", "video": "Video", "live": "Live"}
TYPE_ICONS = {"image": "image", "video": "film", "live": "camera"}
COLUMNS = ("Date", "Type", "Source", "Objects", "Top classes", "Frames", "Avg. time", "Model", "Exported file")


class HistoryPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.visible_records: list[DetectionRecord] = []

        root = page_layout(self)
        header = PageHeader("Detection history", "Every image, video and live session you have processed.")
        self.folder_btn = make_button("Open output folder", "folder", None, "Open the export folder")
        self.clear_btn = make_button("Clear history", "trash", "danger", "Delete all history entries")
        header.add_action(self.folder_btn)
        header.add_action(self.clear_btn)
        root.addWidget(header)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.count_tile = MetricTile("Entries", "0")
        self.objects_tile = MetricTile("Objects detected", "0")
        self.frames_tile = MetricTile("Frames analysed", "0")
        self.top_tile = MetricTile("Most common", "—")
        for t in (self.count_tile, self.objects_tile, self.frames_tile, self.top_tile):
            tiles.addWidget(t)
        root.addLayout(tiles)

        card = Card()
        toolbar = QHBoxLayout()
        self.filter = SegmentedControl(["All", "Images", "Videos", "Live"])
        self.filter.setToolTip("Show only one kind of entry")
        toolbar.addWidget(self.filter)
        toolbar.addStretch(1)
        self.open_btn = make_button("Open exported file", "external", None, "Open the exported file of the selected entry")
        self.reveal_btn = make_button("Show in folder", "folder", None, "Show the exported file in its folder")
        toolbar.addWidget(self.open_btn)
        toolbar.addWidget(self.reveal_btn)
        card.body.addLayout(toolbar)

        self.stack = QStackedWidget()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setSortingEnabled(False)
        hh = self.table.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for col in range(len(COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip("Double-click an entry to open its exported file")
        self.empty = QLabel("No history yet.\nProcessed images, videos and live sessions will be listed here.")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setObjectName("Muted")
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.empty)
        card.body.addWidget(self.stack, 1)
        root.addWidget(card, 1)

        self.filter.changed.connect(lambda _: self.refresh())
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self.open_selected())
        self.open_btn.clicked.connect(self.open_selected)
        self.reveal_btn.clicked.connect(self.reveal_selected)
        self.folder_btn.clicked.connect(self.open_output_folder)
        self.clear_btn.clicked.connect(self.clear_history)
        ctx.historyChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        history = self.ctx.manager.history
        stats = history.stats()
        self.count_tile.set_value(f"{len(history.records):,}")
        self.objects_tile.set_value(f"{stats['objects']:,}")
        self.frames_tile.set_value(f"{stats['frames']:,}")
        top = next(iter(stats["top_classes"]), None)
        self.top_tile.set_value(top or "—")

        kind = FILTERS[max(0, self.filter.current())]
        records = [r for r in reversed(history.records) if kind is None or r.source_type == kind]
        self.visible_records = records
        self.table.setRowCount(len(records))
        for row, r in enumerate(records):
            exported = Path(r.output_path).name if r.output_path else "—"
            classes = ", ".join(f"{name} ({n})" for name, n in list(r.counts_by_class.items())[:4]) or "—"
            avg = f"{r.processing_ms:.0f} ms"
            if r.source_type != "image" and r.duration_s:
                avg += f" · {format_duration(r.duration_s)}"
            values = (r.time.strftime("%d %b %Y  %H:%M"), TYPE_LABELS.get(r.source_type, r.source_type),
                      r.source_name, str(r.objects), classes, f"{r.frames:,}", avg,
                      model_display_name(r.model) if r.model else "—", exported)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 1:
                    item.setIcon(icon(TYPE_ICONS.get(r.source_type, "box"), size=16))
                if col == 3 and r.source_type != "image":
                    item.setToolTip("Estimated distinct objects (peak count per class in a single frame). "
                                    f"Total detections over all frames: {r.total_detections:,}")
                if col == 8 and r.output_path:
                    item.setToolTip(r.output_path)
                self.table.setItem(row, col, item)
        self.stack.setCurrentIndex(0 if records else 1)
        self.clear_btn.setEnabled(bool(history.records))
        self._update_buttons()

    def _selected(self) -> DetectionRecord | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        return self.visible_records[index] if 0 <= index < len(self.visible_records) else None

    def _update_buttons(self) -> None:
        record = self._selected()
        has_file = bool(record and record.output_path and is_openable_output(record.output_path))
        self.open_btn.setEnabled(has_file)
        self.reveal_btn.setEnabled(has_file)

    def open_selected(self) -> None:
        record = self._selected()
        if record is None:
            return
        if not record.output_path:
            self.ctx.notify.emit("info", "Nothing to open", "This entry has not been exported yet.")
            return
        if not Path(record.output_path).exists():
            show_error(self, "File not found", f"“{record.output_path}” no longer exists. It may have been moved or deleted.")
            return
        if not is_openable_output(record.output_path):
            show_error(self, "File not opened", f"“{Path(record.output_path).name}” is not an image or video, "
                       "so VisionLab will not open it.")
            return
        open_path(record.output_path)

    def reveal_selected(self) -> None:
        record = self._selected()
        if record and record.output_path:
            reveal_folder(record.output_path)

    def open_output_folder(self) -> None:
        folder = self.ctx.export_dir
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_error(self, "Folder unavailable", f"“{folder}” could not be created: {exc}")
            return
        open_path(folder)

    def clear_history(self) -> None:
        answer = QMessageBox.question(
            self, "Clear history",
            "Delete all history entries? Exported files are not deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Yes:
            self.ctx.clear_history()
            self.ctx.notify.emit("success", "History cleared", "")
