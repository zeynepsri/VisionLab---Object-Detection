"""Non-blocking toast notifications shown in the top-right corner of the window."""

from __future__ import annotations

from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, QRectF, Qt, QTimer
from PyQt6.QtGui import QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsOpacityEffect, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app import styles
from app.styles import qcolor
from app.widgets.icons import pixmap

_KINDS = {
    "success": ("check", "success"),
    "error": ("alert", "danger"),
    "warning": ("alert", "warning"),
    "info": ("info", "accent"),
}


class Toast(QWidget):
    WIDTH = 360

    def __init__(self, parent: QWidget, kind: str, title: str, message: str):
        super().__init__(parent)
        self.kind = kind if kind in _KINDS else "info"
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.setFixedWidth(self.WIDTH)
        icon_name, color_attr = _KINDS[self.kind]
        self._color = getattr(styles.theme(), color_attr)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        icon = QLabel()
        icon.setPixmap(pixmap(icon_name, self._color, 20))
        icon.setFixedSize(22, 22)
        layout.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        t = QLabel(title)
        t.setTextFormat(Qt.TextFormat.PlainText)
        t.setStyleSheet("font-weight: 600; background: transparent;")
        text.addWidget(t)
        if message:
            m = QLabel(message)
            m.setTextFormat(Qt.TextFormat.PlainText)
            m.setWordWrap(True)
            m.setObjectName("Muted")
            m.setStyleSheet("background: transparent;")
            m.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text.addWidget(m)
        layout.addLayout(text, 1)

        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)
        self._anim = QPropertyAnimation(self._effect, b"opacity", self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.adjustSize()

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)
        p.fillPath(path, qcolor(t.card))
        p.setPen(QPen(qcolor(t.border), 1))
        p.drawPath(path)
        p.fillRect(QRectF(rect.x() + 1, rect.y() + 12, 3, rect.height() - 24), qcolor(self._color))
        p.end()

    def fade_in(self) -> None:
        self._anim.stop()
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def fade_out(self, on_done) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._effect.opacity())
        self._anim.setEndValue(0.0)
        self._anim.finished.connect(on_done)
        self._anim.start()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - click to dismiss
        self._effect.setOpacity(0.0)
        self.hide()


class ToastManager(QObject):
    """Stacks toasts in the top-right corner of ``host`` and removes them automatically."""

    MARGIN = 20
    SPACING = 10

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.host = host
        self.toasts: list[Toast] = []
        host.installEventFilter(self)

    def show(self, kind: str, title: str, message: str = "", duration_ms: int = 4000) -> Toast:
        toast = Toast(self.host, kind, title, message)
        self.toasts.append(toast)
        toast.show()
        toast.raise_()
        self._layout()
        toast.fade_in()
        # The timer is a child of the toast, so it is destroyed with it and can never
        # fire for a toast (or window) that no longer exists.
        timer = QTimer(toast)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self._dismiss(toast))
        timer.start(duration_ms)
        return toast

    def _dismiss(self, toast: Toast) -> None:
        if toast not in self.toasts:
            return

        def remove() -> None:
            if toast in self.toasts:
                self.toasts.remove(toast)
            try:
                toast.deleteLater()
                self._layout()
            except RuntimeError:  # host window already destroyed
                pass

        try:
            toast.fade_out(remove)
        except RuntimeError:  # widget already destroyed
            remove()

    def _layout(self) -> None:
        y = self.MARGIN
        for toast in self.toasts:
            toast.adjustSize()
            x = self.host.width() - toast.width() - self.MARGIN
            toast.move(x, y)
            y += toast.height() + self.SPACING

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.host and event.type() == QEvent.Type.Resize:
            self._layout()
        return False
