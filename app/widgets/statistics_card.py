"""Stat cards (dashboard) and compact metric tiles (detection pages)."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app import styles
from app.styles import qcolor
from app.widgets.icons import pixmap


class IconBadge(QWidget):
    """Rounded square with a themed icon, painted so it follows theme changes."""

    def __init__(self, icon_name: str, size: int = 42, parent: QWidget | None = None):
        super().__init__(parent)
        self.icon_name = icon_name
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(t.feature if not t.dark else t.card_alt))
        p.drawRoundedRect(self.rect(), 12, 12)
        icon_size = int(self.width() * 0.46)
        offset = (self.width() - icon_size) // 2
        p.drawPixmap(offset, offset, pixmap(self.icon_name, t.rail_active, icon_size))
        p.end()


class StatCard(QFrame):
    """Dashboard card: icon, label, big value and a caption."""

    def __init__(self, title: str, icon_name: str, value: str = "0", caption: str = "",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)
        layout.addWidget(IconBadge(icon_name), 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("StatLabel")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("StatValue")
        self.caption_label = QLabel(caption)
        self.caption_label.setObjectName("Dim")
        text.addWidget(self.title_label)
        text.addWidget(self.value_label)
        text.addWidget(self.caption_label)
        layout.addLayout(text, 1)

    def set_value(self, value: str, caption: str | None = None) -> None:
        self.value_label.setText(value)
        if caption is not None:
            self.caption_label.setText(caption)


class MetricTile(QFrame):
    """Compact label/value tile used in result panels."""

    def __init__(self, label: str, value: str = "—", tooltip: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("CardInner")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)
        self.label = QLabel(label)
        self.label.setObjectName("StatLabel")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("StatValueSmall")
        layout.addWidget(self.label)
        layout.addWidget(self.value_label)
        if tooltip:
            self.setToolTip(tooltip)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)
