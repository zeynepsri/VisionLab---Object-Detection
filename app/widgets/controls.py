"""Small reusable building blocks shared by every page."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QSizePolicy, QSlider, QVBoxLayout, QWidget)

from app.widgets.icons import set_button_icon


def make_button(text: str, icon_name: str | None = None, variant: str | None = None,
                tooltip: str | None = None, icon_size: int = 16) -> QPushButton:
    """Create a styled button. ``variant``: primary, danger, ghost, hero, feature or None."""
    btn = QPushButton(f" {text}" if text and icon_name else text)  # breathing room after the icon
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if variant:
        btn.setProperty("variant", variant)
    if icon_name:
        role = {"primary": "white", "hero": "white", "feature": "feature", "danger": "danger",
                "ghost": "muted"}.get(variant or "", "text")
        set_button_icon(btn, icon_name, role, icon_size)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


class Card(QFrame):
    """Rounded panel with an optional title row. Add content to ``card.body``."""

    def __init__(self, title: str | None = None, subtitle: str | None = None, parent: QWidget | None = None,
                 margins: int = 18, spacing: int = 12):
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(margins, margins, margins, margins)
        outer.setSpacing(spacing)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.title_label: QLabel | None = None
        if title:
            text_box = QVBoxLayout()
            text_box.setSpacing(2)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            text_box.addWidget(self.title_label)
            if subtitle:
                sub = QLabel(subtitle)
                sub.setObjectName("CardSubtitle")
                sub.setWordWrap(True)
                text_box.addWidget(sub)
            self.header.addLayout(text_box, 1)
            outer.addLayout(self.header)
        self.body = QVBoxLayout()
        self.body.setSpacing(spacing)
        outer.addLayout(self.body, 1)

    def add_header_widget(self, widget: QWidget) -> None:
        self.header.addWidget(widget, 0, Qt.AlignmentFlag.AlignTop)


class Divider(QFrame):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Divider")
        self.setFrameShape(QFrame.Shape.NoFrame)


class LabeledSlider(QWidget):
    """Slider for a value in [minimum, maximum] with a title and a live value read-out."""

    valueChanged = pyqtSignal(float)

    def __init__(self, title: str, value: float, minimum: float = 0.0, maximum: float = 1.0,
                 step: float = 0.01, tooltip: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._step = step
        self._decimals = 2 if step < 0.1 else 1
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        row = QHBoxLayout()
        label = QLabel(title)
        self.value_label = QLabel()
        self.value_label.setObjectName("Badge")
        self.value_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row.addWidget(label)
        row.addStretch(1)
        row.addWidget(self.value_label)
        layout.addLayout(row)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(round(minimum / step), round(maximum / step))
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.slider.valueChanged.connect(self._on_change)
        layout.addWidget(self.slider)
        if tooltip:
            self.setToolTip(tooltip)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.set_value(value)

    def _on_change(self, raw: int) -> None:
        value = round(raw * self._step, 4)
        self.value_label.setText(f"{value:.{self._decimals}f}")
        self.valueChanged.emit(value)

    def value(self) -> float:
        return round(self.slider.value() * self._step, 4)

    def set_value(self, value: float) -> None:
        raw = round(value / self._step)
        if raw == self.slider.value():
            self.value_label.setText(f"{self.value():.{self._decimals}f}")
        self.slider.setValue(raw)


class SegmentedControl(QFrame):
    """A row of mutually exclusive toggle buttons."""

    changed = pyqtSignal(int)

    def __init__(self, labels: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Segmented")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: list[QPushButton] = []
        for i, text in enumerate(labels):
            btn = QPushButton(text)
            btn.setProperty("variant", "segment")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.group.addButton(btn, i)
            self.buttons.append(btn)
            layout.addWidget(btn)
        self.buttons[0].setChecked(True)
        self.group.idClicked.connect(self.changed.emit)

    def current(self) -> int:
        return self.group.checkedId()

    def set_current(self, index: int) -> None:
        self.buttons[index].setChecked(True)


class Kicker(QLabel):
    """Monospace section label in the instrument style: ``-- readout --``."""

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(f"-- {text} --", parent)
        self.setObjectName("Kicker")


class PageHeader(QWidget):
    """Title (+ monospace meta) and subtitle on the left, action widgets on the right."""

    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(2)
        title_row = QHBoxLayout()
        title_row.setSpacing(12)
        t = QLabel(title)
        t.setObjectName("PageTitle")
        title_row.addWidget(t)
        #: Monospace detail shown next to the title (file name, size, ...).
        self.meta = QLabel("")
        self.meta.setObjectName("MonoMuted")
        title_row.addWidget(self.meta, 1, Qt.AlignmentFlag.AlignBaseline)
        s = QLabel(subtitle)
        s.setObjectName("PageSubtitle")
        s.setWordWrap(True)
        s.setVisible(bool(subtitle))
        text.addLayout(title_row)
        text.addWidget(s)
        layout.addLayout(text, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(10)
        layout.addLayout(self.actions)

    def add_action(self, widget: QWidget) -> None:
        self.actions.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)


def page_layout(page: QWidget, scrollable: bool = False) -> QVBoxLayout:
    """Standard page padding. With ``scrollable`` the content sits in a scroll area."""
    page.setObjectName("Page")
    outer = QVBoxLayout(page)
    if not scrollable:
        outer.setContentsMargins(0, 16, 0, 16)
        outer.setSpacing(16)
        return outer
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    body = QWidget()
    body.setObjectName("ScrollBody")
    scroll.setWidget(body)
    outer.addWidget(scroll)
    inner = QVBoxLayout(body)
    inner.setContentsMargins(0, 16, 0, 16)
    inner.setSpacing(16)
    return inner


def info_row(label: str, value: str = "—") -> tuple[QWidget, QLabel]:
    """A ``label ........ value`` row; returns the row widget and the value label."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    name = QLabel(label)
    name.setObjectName("Muted")
    val = QLabel(value)
    val.setObjectName("Mono")
    val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    val.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    layout.addWidget(name)
    layout.addWidget(val, 1)
    return row, val
