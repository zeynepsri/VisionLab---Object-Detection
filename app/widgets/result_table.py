"""Detection results: a per-object table and the combined results panel."""

from __future__ import annotations

from functools import lru_cache

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QGridLayout, QHeaderView, QLabel, QStyledItemDelegate,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from app import styles
from app.styles import qcolor
from app.widgets.charts import BarChart
from app.widgets.controls import Kicker
from app.widgets.statistics_card import MetricTile
from core.detector import Detection, DetectionResult
from core.image_processor import class_color_hex

CONFIDENCE_ROLE = Qt.ItemDataRole.UserRole + 1


@lru_cache(maxsize=64)
def _dot_icon(color: str) -> QIcon:
    px = QPixmap(24, 24)
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(5, 5, 14, 14), 4, 4)
    p.end()
    return QIcon(px)


class ConfidenceDelegate(QStyledItemDelegate):
    """Paints the confidence as a small bar plus a percentage."""

    def paint(self, painter: QPainter, option, index) -> None:
        value = index.data(CONFIDENCE_ROLE)
        if value is None:
            return super().paint(painter, option, index)
        t = styles.theme()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(6, 0, -6, 0)
        text_w = 42.0
        bar = QRectF(rect.x(), rect.center().y() - 2.5, max(10.0, rect.width() - text_w - 6), 5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(t.card_alt if not t.dark else t.border_soft))
        painter.drawRoundedRect(bar, 2.5, 2.5)
        fill = QRectF(bar.x(), bar.y(), bar.width() * float(value), bar.height())
        color = t.success if value >= 0.7 else (t.warning if value >= 0.4 else t.danger)
        painter.setBrush(qcolor(color))
        painter.drawRoundedRect(fill, 2.5, 2.5)
        painter.setPen(qcolor(t.text))
        painter.setFont(styles.mono_font(9))
        painter.drawText(QRectF(bar.right() + 6, rect.y(), text_w, rect.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{value * 100:.0f}%")
        painter.restore()


class DetectionTable(QTableWidget):
    """One row per detected object: class, confidence and box size."""

    HEADERS = ("Object", "Confidence", "Box (w×h)")

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0, len(self.HEADERS), parent)
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWordWrap(False)
        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setColumnWidth(1, 120)
        self.verticalHeader().setDefaultSectionSize(34)
        self.setItemDelegateForColumn(1, ConfidenceDelegate(self))
        self.setToolTip("Every object found in the image, sorted by confidence")

    def set_detections(self, detections: list[Detection]) -> None:
        self.setRowCount(len(detections))
        for row, det in enumerate(detections):
            name = QTableWidgetItem(_dot_icon(class_color_hex(det.class_id)), det.class_name)
            name.setToolTip(f"{det.class_name} (class id {det.class_id})")
            conf = QTableWidgetItem()
            conf.setData(CONFIDENCE_ROLE, det.confidence)
            conf.setToolTip(f"Confidence {det.confidence:.3f}")
            box = QTableWidgetItem(f"{det.width}×{det.height}")
            x1, y1, x2, y2 = det.bbox
            box.setToolTip(f"x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            self.setItem(row, 0, name)
            self.setItem(row, 1, conf)
            self.setItem(row, 2, box)


def class_colors(class_ids: dict[str, int]) -> dict[str, str]:
    return {name: class_color_hex(cid) for name, cid in class_ids.items()}


class ResultsPanel(QWidget):
    """Summary tiles, a per-class chart and the detection table."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        tiles = QGridLayout()
        tiles.setSpacing(8)
        self.total_tile = MetricTile("Objects", "0", "Total number of detected objects")
        self.classes_tile = MetricTile("Classes", "0", "Number of different object types")
        self.time_tile = MetricTile("Time", "—", "Processing time for this image (inference + post-processing)")
        tiles.addWidget(self.total_tile, 0, 0)
        tiles.addWidget(self.classes_tile, 0, 1)
        tiles.addWidget(self.time_tile, 0, 2)
        layout.addLayout(tiles)

        layout.addWidget(Kicker("per class"))
        self.chart = BarChart(auto_height=True, empty_text="Run detection to see results")
        self.chart.set_data({})
        layout.addWidget(self.chart)

        layout.addWidget(Kicker("detections"))
        self.table = DetectionTable()
        self.table.setMinimumHeight(180)
        layout.addWidget(self.table, 1)

    def set_result(self, result: DetectionResult | None) -> None:
        if result is None:
            self.total_tile.set_value("0")
            self.classes_tile.set_value("0")
            self.time_tile.set_value("—")
            self.chart.set_data({})
            self.table.set_detections([])
            return
        counts = result.counts_by_class
        self.total_tile.set_value(str(result.total))
        self.classes_tile.set_value(str(len(counts)))
        self.time_tile.set_value(f"{result.inference_ms:.0f} ms")
        self.chart.set_data(counts, class_colors(result.class_ids))
        self.table.set_detections(result.detections)

    def refresh_theme(self) -> None:
        self.chart.render()
        self.table.viewport().update()
