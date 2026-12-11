"""Painted pieces of the Studio look: instrument grids, the ring chart, thumbnails and class chips."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QSizePolicy, QWidget

from app import styles
from app.styles import mono_font, qcolor
from app.widgets.icons import pixmap

#: Text colours on the (always dark) image surfaces.
SURFACE_TEXT = "#F3E4E2"


def paint_grid(p: QPainter, rect: QRectF, t: styles.Theme, step: int = 22) -> None:
    """Fill ``rect`` with the dark image surface and a faint measuring grid."""
    p.fillRect(rect, qcolor(t.viewer_bg))
    p.setPen(QPen(qcolor(t.grid_line), 1))
    x = rect.left() + step
    while x < rect.right():
        p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        x += step
    y = rect.top() + step
    while y < rect.bottom():
        p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        y += step


def paint_corner_marks(p: QPainter, rect: QRectF, color, length: float = 14, inset: float = 10) -> None:
    """Viewfinder brackets in the four corners of ``rect``."""
    p.setPen(QPen(color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    r = rect.adjusted(inset, inset, -inset, -inset)
    for cx, cy, dx, dy in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                           (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
        p.drawLine(QPointF(cx, cy), QPointF(cx + dx * length, cy))
        p.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * length))


class GridThumb(QWidget):
    """Small dark grid tile with an icon, used as a thumbnail in lists."""

    def __init__(self, icon_name: str, size: int = 38, parent: QWidget | None = None):
        super().__init__(parent)
        self.icon_name = icon_name
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 10, 10)
        p.setClipPath(path)
        paint_grid(p, QRectF(self.rect()), t, step=8)
        icon = int(self.width() * 0.46)
        off = (self.width() - icon) // 2
        p.drawPixmap(off, off, pixmap(self.icon_name, t.rail_active, icon))
        p.end()


class ClassChip(QWidget):
    """Round chip with the first letter of a class name (full name and count in the tooltip)."""

    def __init__(self, name: str, count: int, color: str, strong: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.name, self.color, self.strong = name, color, strong
        self.setFixedSize(34, 34)
        self.setToolTip(f"<b>{name}</b><br>{count:,} detected")

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(self.color) if self.strong else qcolor(self.color, 40))
        p.drawEllipse(rect)
        p.setPen(qcolor("#FFFFFF" if self.strong else (t.text if not t.dark else SURFACE_TEXT)))
        p.setFont(mono_font(10, bold=True))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.name[:1].upper())
        if self.strong:  # "currently leading" marker
            p.setBrush(qcolor(t.accent2))
            p.setPen(QPen(qcolor(t.card), 2))
            p.drawEllipse(QRectF(rect.right() - 9, rect.top() - 1, 10, 10))
        p.end()


class RingChart(QWidget):
    """Donut chart of ``{label: value}`` with the total in monospace in the middle."""

    def __init__(self, center_label: str = "objects", max_items: int = 4, parent: QWidget | None = None):
        super().__init__(parent)
        self.center_label = center_label
        self.max_items = max_items
        self._items: list[tuple[str, float, str]] = []
        self.setMinimumSize(150, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, data: dict[str, float]) -> list[tuple[str, float, str]]:
        """Set the data; returns ``(label, value, colour)`` per segment for a legend."""
        colors = styles.theme().series()
        ordered = sorted(data.items(), key=lambda kv: (-kv[1], kv[0]))
        items = ordered[: self.max_items]
        rest = sum(v for _, v in ordered[self.max_items:])
        if rest:
            items.append(("other", rest))
        self._items = [(name, value, colors[min(i, len(colors) - 1)]) for i, (name, value) in enumerate(items)]
        self.update()
        return list(self._items)

    def total(self) -> float:
        return sum(v for _, v, _ in self._items)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height()) - 8
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        thickness = max(8.0, side * 0.075)
        ring = rect.adjusted(thickness / 2, thickness / 2, -thickness / 2, -thickness / 2)
        total = self.total()

        p.setPen(QPen(qcolor(t.card_alt if not t.dark else t.border_soft), thickness))
        p.drawEllipse(ring)
        if total > 0:
            start = 90.0
            gap = 3.0 if len(self._items) > 1 else 0.0
            for _, value, color in self._items:
                span = 360.0 * value / total
                pen = QPen(qcolor(color), thickness)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                p.setPen(pen)
                p.drawArc(ring, int((start - gap / 2) * 16), int(-(span - gap) * 16))
                start -= span

        p.setPen(qcolor(t.text_muted))
        font = p.font()
        font.setPointSizeF(9)
        p.setFont(font)
        p.drawText(QRectF(rect.x(), rect.center().y() - 26, rect.width(), 18),
                   Qt.AlignmentFlag.AlignCenter, self.center_label)
        p.setPen(qcolor(t.text))
        p.setFont(mono_font(max(14.0, side / 9)))
        p.drawText(QRectF(rect.x(), rect.center().y() - 8, rect.width(), side / 6 + 8),
                   Qt.AlignmentFlag.AlignCenter, f"{total:,.0f}")
        p.end()


class ClickableFrame(QFrame):
    """A frame that behaves like a button (used for list rows and tool tiles)."""

    clicked = pyqtSignal()

    def __init__(self, object_name: str = "ListRow", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class ActivityBars(QWidget):
    """Instrument-style column chart: one bar per day, value labels in monospace."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._days: list[tuple[str, float]] = []
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_data(self, days: list[tuple[str, float]]) -> None:
        """``days``: ``(label, value)`` from oldest to newest."""
        self._days = list(days)
        self.update()

    def _bar_rects(self) -> list[QRectF]:
        n = len(self._days)
        if not n:
            return []
        top, bottom = 18.0, self.height() - 22.0
        slot = self.width() / n
        width = max(4.0, min(26.0, slot * 0.56))
        vmax = max((v for _, v in self._days), default=0) or 1
        rects = []
        for i, (_, value) in enumerate(self._days):
            h = (bottom - top) * value / vmax
            x = i * slot + (slot - width) / 2
            rects.append(QRectF(x, bottom - max(h, 2.0), width, max(h, 2.0)))
        return rects

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bottom = self.height() - 22.0
        p.setPen(QPen(qcolor(t.border_soft), 1, Qt.PenStyle.DashLine))
        for frac in (0.0, 0.5):
            y = 18 + (bottom - 18) * frac
            p.drawLine(QPointF(0, y), QPointF(self.width(), y))
        p.setPen(QPen(qcolor(t.border), 1))
        p.drawLine(QPointF(0, bottom), QPointF(self.width(), bottom))

        rects = self._bar_rects()
        last = len(rects) - 1
        p.setFont(mono_font(8))
        for i, (rect, (label, value)) in enumerate(zip(rects, self._days)):
            p.setPen(Qt.PenStyle.NoPen)
            color = t.accent if i == last else (t.feature if not t.dark else t.text_dim)
            p.setBrush(qcolor(color, 255 if value else 60))
            p.drawRoundedRect(rect, 3, 3)
            if value:
                p.setPen(qcolor(t.text_muted))
                p.drawText(QRectF(rect.center().x() - 20, rect.top() - 16, 40, 14),
                           Qt.AlignmentFlag.AlignCenter, f"{value:,.0f}")
            if i == last or i % 2 == (last % 2):
                p.setPen(qcolor(t.accent_pressed if i == last and not t.dark else t.text_dim))
                p.drawText(QRectF(rect.center().x() - 24, bottom + 4, 48, 16),
                           Qt.AlignmentFlag.AlignCenter, label)
        p.end()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        from PyQt6.QtWidgets import QToolTip
        pos = event.position()
        for rect, (label, value) in zip(self._bar_rects(), self._days):
            if rect.left() - 6 <= pos.x() <= rect.right() + 6:
                QToolTip.showText(event.globalPosition().toPoint(), f"{label}: {value:,.0f} objects", self)
                return
        QToolTip.hideText()
