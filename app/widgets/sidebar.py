"""Top navigation bar: a dark maroon strip with the logo, pages and model status."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from app import styles
from app.styles import qcolor
from app.widgets.icons import pixmap, set_button_icon

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("Dashboard", "dashboard", "Overview of your activity"),
    ("Image Detection", "image", "Detect objects in a photo"),
    ("Video Detection", "film", "Process a video frame by frame"),
    ("Live Detection", "camera", "Real-time detection from a webcam"),
    ("Detection History", "history", "Everything you have processed"),
    ("Settings", "settings", "Model, thresholds, device and theme"),
    ("About", "info", "About VisionLab"),
)

BAR_HEIGHT = 60


class LogoMark(QWidget):
    """Coral tile with the VisionLab mark."""

    def __init__(self, size: int = 40, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(t.accent))
        radius = self.width() * 0.28
        p.drawRoundedRect(QRectF(self.rect()), radius, radius)
        size = int(self.width() * 0.58)
        offset = (self.width() - size) // 2
        p.drawPixmap(offset, offset, pixmap("logo", "#FFFFFF", size))
        p.end()


class StatusDot(QWidget):
    COLORS = {"ready": "accent2", "loading": "warning", "error": "danger", "idle": "rail_text"}

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = "idle"
        self.setFixedSize(10, 10)

    def set_state(self, state: str) -> None:
        self.state = state
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(getattr(t, self.COLORS.get(self.state, "rail_text"))))
        p.drawEllipse(self.rect().adjusted(1, 1, -1, -1))
        p.end()


class Sidebar(QFrame):
    """Top navigation bar (kept under its historical name): logo, pages and model status."""

    pageRequested = pyqtSignal(int)

    #: Pages shown with icon + label on the left; the rest are icon-only on the right.
    LABELLED = 5
    SHORT_LABELS = ("Dashboard", "Image", "Video", "Live", "History", "Settings", "About")

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedHeight(BAR_HEIGHT)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 16, 0)
        layout.setSpacing(4)
        middle = Qt.AlignmentFlag.AlignVCenter

        logo = LogoMark(36)
        logo.setToolTip("VisionLab · Object Detection Studio")
        layout.addWidget(logo, 0, middle)
        layout.addSpacing(8)
        title = QLabel("VisionLab")
        title.setObjectName("BarTitle")
        layout.addWidget(title, 0, middle)
        layout.addSpacing(22)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: list[QPushButton] = []
        for index, (text, icon_name, tip) in enumerate(NAV_ITEMS):
            if index == self.LABELLED:
                layout.addStretch(1)
            labelled = index < self.LABELLED
            btn = QPushButton(f" {self.SHORT_LABELS[index]}" if labelled else "")
            btn.setObjectName("NavButton" if labelled else "NavIconButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"<b>{text}</b><br>{tip} · Ctrl+{index + 1}")
            btn.setAccessibleName(text)
            set_button_icon(btn, icon_name, "nav", 18)
            self.group.addButton(btn, index)
            self.buttons.append(btn)
            layout.addWidget(btn, 0, middle)
        self.group.idClicked.connect(self.pageRequested.emit)
        self.buttons[0].setChecked(True)

        layout.addSpacing(10)
        divider = QFrame()
        divider.setObjectName("RailDivider")
        divider.setFixedSize(1, 26)
        layout.addWidget(divider, 0, middle)
        layout.addSpacing(14)
        self.status_dot = StatusDot()
        layout.addWidget(self.status_dot, 0, middle)
        layout.addSpacing(6)
        self.status_caption = QLabel("idle")
        self.status_caption.setObjectName("RailCaption")
        layout.addWidget(self.status_caption, 0, middle)
        self.model_name = ""
        self.status_text = ""

    def set_current(self, index: int) -> None:
        self.buttons[index].setChecked(True)

    def set_model_status(self, model_name: str, state: str, text: str) -> None:
        self.model_name, self.status_text = model_name, text
        self.status_dot.set_state(state)
        where = {"ready": text.split("·")[-1].strip().lower() or "ready",
                 "loading": "loading…", "error": "error"}.get(state, "idle")
        self.status_caption.setText(f"{model_name.lower()} · {where}")
        tip = f"<b>{model_name}</b><br>{text}"
        self.status_dot.setToolTip(tip)
        self.status_caption.setToolTip(tip)
