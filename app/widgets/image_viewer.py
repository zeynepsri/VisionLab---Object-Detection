"""Image/video display surface with empty state, drag-and-drop and a loading overlay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QSizePolicy, QWidget

from app import styles
from app.styles import mono_font, qcolor
from app.widgets.icons import pixmap as icon_pixmap
from app.widgets.studio import SURFACE_TEXT, paint_corner_marks, paint_grid


def cv_to_qimage(frame: np.ndarray) -> QImage:
    """Convert a BGR (or grayscale) uint8 array to a QImage that owns its data."""
    frame = np.ascontiguousarray(frame)
    if frame.ndim == 2:
        h, w = frame.shape
        return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_Grayscale8).copy()
    h, w, channels = frame.shape
    if channels == 4:
        return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_ARGB32).copy()
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


class ImageViewer(QWidget):
    """Shows a frame scaled to fit, keeping its aspect ratio."""

    fileDropped = pyqtSignal(str)
    clicked = pyqtSignal()

    def __init__(self, empty_title: str = "No image", empty_hint: str = "", icon_name: str = "image",
                 accepted_extensions: frozenset[str] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.empty_title = empty_title
        self.empty_hint = empty_hint
        self.icon_name = icon_name
        self.accepted_extensions = accepted_extensions
        self.setAcceptDrops(accepted_extensions is not None)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 180)

        self._image: QImage | None = None
        self._scaled: QPixmap | None = None
        self._drag_active = False
        self._loading = False
        self._loading_text = ""
        self._angle = 0
        self._spinner = QTimer(self)
        self._spinner.setInterval(16)
        self._spinner.timeout.connect(self._advance_spinner)

    # -- public API ------------------------------------------------------- #
    def set_frame(self, frame: np.ndarray) -> None:
        self.set_qimage(cv_to_qimage(frame))

    def set_qimage(self, image: QImage) -> None:
        self._image = image
        self._rescale()
        self.update()

    def clear(self) -> None:
        self._image = None
        self._scaled = None
        self.update()

    def has_image(self) -> bool:
        return self._image is not None

    def set_loading(self, loading: bool, text: str = "") -> None:
        self._loading = loading
        self._loading_text = text
        if loading and not self._spinner.isActive():
            self._spinner.start()
        elif not loading:
            self._spinner.stop()
        self.update()

    def set_empty_text(self, title: str, hint: str = "") -> None:
        self.empty_title, self.empty_hint = title, hint
        self.update()

    # -- internals -------------------------------------------------------- #
    def _content_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(1, 1, -1, -1)

    def _rescale(self) -> None:
        if self._image is None:
            self._scaled = None
            return
        ratio = self.devicePixelRatioF()
        target = self._content_rect().size() * ratio
        scaled = self._image.scaled(int(target.width()), int(target.height()),
                                    Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
        px = QPixmap.fromImage(scaled)
        px.setDevicePixelRatio(ratio)
        self._scaled = px

    def _advance_spinner(self) -> None:
        self._angle = (self._angle + 6) % 360
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self._rescale()
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._content_rect()
        clip = QPainterPath()
        clip.addRoundedRect(rect, 16, 16)
        p.setClipPath(clip)
        paint_grid(p, rect, t)

        if self._scaled is not None:
            size = self._scaled.deviceIndependentSize()
            x = rect.x() + (rect.width() - size.width()) / 2
            y = rect.y() + (rect.height() - size.height()) / 2
            p.drawPixmap(int(x), int(y), self._scaled)
        else:
            self._paint_empty(p, rect, t)

        if self._loading:
            self._paint_loading(p, rect, t)
        p.setClipping(False)

        if self._drag_active:
            pen = QPen(qcolor(t.accent), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 16, 16)
        elif self._image is None:
            paint_corner_marks(p, rect, qcolor(t.rail_text, 150))
        p.end()

    def _paint_empty(self, p: QPainter, rect: QRectF, t) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        badge = QRectF(cx - 28, cy - 60, 56, 56)
        p.setPen(QPen(qcolor(t.rail_active, 110), 1.2))
        p.setBrush(qcolor(t.viewer_bg))
        p.drawRoundedRect(badge, 14, 14)
        icon_name = "upload" if self.acceptDrops() and self._drag_active else self.icon_name
        p.drawPixmap(int(cx - 13), int(cy - 45), icon_pixmap(icon_name, t.rail_active, 26))

        p.setPen(qcolor(SURFACE_TEXT))
        font = p.font()
        font.setPointSizeF(11.5)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(rect.x() + 16, cy + 10, rect.width() - 32, 26),
                   Qt.AlignmentFlag.AlignCenter, self.empty_title)
        if self.empty_hint:
            font.setBold(False)
            font.setPointSizeF(9.5)
            p.setFont(font)
            p.setPen(qcolor(t.rail_text))
            p.drawText(QRectF(rect.x() + 24, cy + 38, rect.width() - 48, 44),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                       self.empty_hint)

    def _paint_loading(self, p: QPainter, rect: QRectF, t) -> None:
        p.fillRect(rect, qcolor(t.viewer_bg, 190))
        c = rect.center()
        radius = 20
        arc = QRectF(c.x() - radius, c.y() - radius - 14, radius * 2, radius * 2)
        p.setPen(QPen(qcolor(t.grid_line), 4))
        p.drawEllipse(arc)
        pen = QPen(qcolor(t.accent), 4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(arc, -self._angle * 16, 100 * 16)
        if self._loading_text:
            p.setPen(qcolor(SURFACE_TEXT))
            p.setFont(mono_font(9.5))
            p.drawText(QRectF(rect.x(), c.y() + 18, rect.width(), 24), Qt.AlignmentFlag.AlignCenter,
                       self._loading_text)

    # -- drag & drop ------------------------------------------------------ #
    def _accepted_path(self, event) -> str | None:
        if not event.mimeData().hasUrls():
            return None
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if self.accepted_extensions is None or Path(path).suffix.lower() in self.accepted_extensions:
                    return path
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._accepted_path(event):
            self._drag_active = True
            event.acceptProposedAction()
            self.update()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._accepted_path(event):
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._drag_active = False
        self.update()

    def dropEvent(self, event) -> None:  # noqa: N802
        self._drag_active = False
        self.update()
        path = self._accepted_path(event)
        if path:
            event.acceptProposedAction()
            self.fileDropped.emit(path)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._image is None and not self._loading:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._image is None and self.acceptDrops():
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()
        super().enterEvent(event)
