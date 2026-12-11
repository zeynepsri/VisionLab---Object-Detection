"""Dashboard: feature card, recent runs, tools, statistics ring and a system read-out strip."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QPainterPath
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app import styles
from app.app_context import AppContext
from app.styles import mono_font, qcolor
from app.views.common import PAGE_HISTORY, PAGE_IMAGE, PAGE_LIVE, PAGE_SETTINGS, PAGE_VIDEO, relative_time
from app.widgets.controls import Kicker, make_button, page_layout
from app.widgets.icons import pixmap
from app.widgets.studio import (SURFACE_TEXT, ActivityBars, ClassChip, ClickableFrame, GridThumb, RingChart,
                                paint_corner_marks, paint_grid)
from core.detection_manager import DetectionRecord
from core.image_processor import class_color_hex
from utils.config import model_description

TYPE_ICONS = {"image": "image", "video": "film", "live": "camera"}
RECENT_ROWS = 4


def _greeting() -> str:
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 18:
        return "Good afternoon"
    return "Good evening"


def _label(text: str, name: str | None = None, wrap: bool = False) -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def record_detail(record: DetectionRecord) -> str:
    """Short monospace summary of a run, e.g. ``5 obj · 110ms``."""
    if record.source_type == "image":
        return f"{record.objects} obj · {record.processing_ms:.0f}ms"
    frames = f"{record.frames} frm"
    return f"{frames} · {record.objects} obj"


class ViewfinderPreview(QWidget):
    """Instrument-style camera placeholder inside the feature card."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(220, 150)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event) -> None:  # noqa: N802
        t = styles.theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)
        p.setClipPath(path)
        paint_grid(p, rect, t, step=18)
        paint_corner_marks(p, rect, qcolor(t.rail_active, 200), length=16, inset=12)
        c = rect.center()
        p.setPen(qcolor(t.rail_active, 160))
        p.drawEllipse(c, 16, 16)
        p.drawLine(int(c.x() - 26), int(c.y()), int(c.x() - 8), int(c.y()))
        p.drawLine(int(c.x() + 8), int(c.y()), int(c.x() + 26), int(c.y()))
        p.drawLine(int(c.x()), int(c.y() - 26), int(c.x()), int(c.y() - 8))
        p.drawLine(int(c.x()), int(c.y() + 8), int(c.x()), int(c.y() + 26))
        p.setFont(mono_font(8.5))
        p.setPen(qcolor(SURFACE_TEXT, 170))
        p.drawText(QRectF(rect.x() + 18, rect.bottom() - 30, rect.width() - 36, 16),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "CAM · standby")
        p.setPen(qcolor(t.rail_active))
        p.drawText(QRectF(rect.x() + 18, rect.bottom() - 30, rect.width() - 36, 16),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "80 cls")
        p.end()


class RecentRow(ClickableFrame):
    def __init__(self, record: DetectionRecord, parent: QWidget | None = None):
        super().__init__("ListRow", parent)
        self.setToolTip("Open the detection history")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 12, 8)
        layout.setSpacing(12)
        layout.addWidget(GridThumb(TYPE_ICONS.get(record.source_type, "box")))
        text = QVBoxLayout()
        text.setSpacing(1)
        name = _label(record.source_name)
        name.setStyleSheet("font-weight: 600;")
        partial = record.source_type == "video" and record.frames == 0
        detail = _label(record_detail(record), "MonoAccent" if partial else "MonoMuted")
        text.addWidget(name)
        text.addWidget(detail)
        layout.addLayout(text, 1)
        layout.addWidget(_label(relative_time(record.time), "MonoMuted"))
        chevron = QLabel()
        chevron.setPixmap(pixmap("chevron-right", styles.theme().text_dim, 16))
        layout.addWidget(chevron)


class ToolTile(ClickableFrame):
    def __init__(self, icon_name: str, title: str, description: str, parent: QWidget | None = None):
        super().__init__("ListRow", parent)
        self.icon_name = icon_name
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(4)
        self.icon = QLabel()
        layout.addWidget(self.icon)
        layout.addSpacing(6)
        title_label = _label(title)
        title_label.setStyleSheet("font-size: 12pt; font-weight: 600;")
        layout.addWidget(title_label)
        layout.addWidget(_label(description, "Muted", wrap=True))
        layout.addStretch(1)
        self.metric = _label("—", "MonoAccent")
        layout.addWidget(self.metric)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        t = styles.theme()
        self.icon.setPixmap(pixmap(self.icon_name, t.feature if not t.dark else t.accent, 22))


class DashboardPage(QWidget):
    navigate = pyqtSignal(int)

    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        root = page_layout(self, scrollable=True)
        root.addLayout(self._build_top_bar())

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(14)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)

        grid.addWidget(self._build_feature(), 0, 0)
        grid.addWidget(self._build_recent(), 0, 1)
        grid.addLayout(self._build_tools(), 1, 0)
        grid.addWidget(self._build_activity(), 2, 0)
        grid.addWidget(self._build_statistics(), 1, 1, 2, 1)
        grid.addWidget(self._build_chips(), 0, 2, 3, 1)
        grid.setRowStretch(2, 1)
        root.addLayout(grid, 1)
        root.addWidget(self._build_system_strip())

        ctx.historyChanged.connect(self.refresh)
        ctx.settingsChanged.connect(self.refresh_system)
        ctx.modelStatusChanged.connect(self.refresh_system)
        ctx.devicesChanged.connect(self.refresh_system)
        ctx.themeChanged.connect(self._on_theme)
        self.refresh()
        self.refresh_system()

    # -- building blocks --------------------------------------------------- #
    def _build_top_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(14)
        self.greeting = QLabel()
        self.greeting.setObjectName("Greeting")
        self._set_greeting()
        bar.addWidget(self.greeting)
        bar.addWidget(_label("[1] dash · [2] image · [3] video · [4] live · [5] history", "MonoMuted"))
        bar.addStretch(1)

        return bar

    def _build_feature(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Feature")
        card.setMinimumHeight(250)
        row = QHBoxLayout(card)
        row.setContentsMargins(22, 20, 18, 18)
        row.setSpacing(18)
        text = QVBoxLayout()
        text.setSpacing(8)
        text.addWidget(_label("[ live · webcam ]", "FeatureTag"), 0, Qt.AlignmentFlag.AlignLeft)
        self.hero_title = _label("Live detection", "HeroTitle")
        text.addWidget(self.hero_title)
        text.addWidget(_label("Real-time YOLO on your webcam: 80 object classes, with boxes and counts "
                              "in every frame. Everything runs on this computer.", "HeroText", wrap=True))
        text.addStretch(1)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        start = make_button("Start camera", "play", "primary", "Open live detection (Ctrl+4)")
        start.clicked.connect(lambda: self.navigate.emit(PAGE_LIVE))
        image = make_button("Detect in an image", "image", "feature", "Open image detection (Ctrl+2)")
        image.clicked.connect(lambda: self.navigate.emit(PAGE_IMAGE))
        actions.addWidget(start)
        actions.addWidget(image)
        actions.addStretch(1)
        text.addLayout(actions)
        row.addLayout(text, 3)
        row.addWidget(ViewfinderPreview(), 2)
        return card

    def _build_recent(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_label("Recent runs", "CardTitle"))
        head.addStretch(1)
        view_all = make_button("View all", None, "ghost", "Open the detection history")
        view_all.clicked.connect(lambda: self.navigate.emit(PAGE_HISTORY))
        head.addWidget(view_all)
        layout.addLayout(head)
        self.activity_list = QVBoxLayout()
        self.activity_list.setSpacing(8)
        layout.addLayout(self.activity_list)
        layout.addStretch(1)
        return box

    def _build_tools(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(8)
        box.addWidget(_label("Tools", "CardTitle"))
        row = QHBoxLayout()
        row.setSpacing(10)
        self.image_tile = ToolTile("image", "Image", "Drop a photo, get labelled objects")
        self.video_tile = ToolTile("film", "Video", "Frame by frame, with export")
        self.live_tile = ToolTile("camera", "Live", "Webcam detection in real time")
        for tile, page in ((self.image_tile, PAGE_IMAGE), (self.video_tile, PAGE_VIDEO),
                           (self.live_tile, PAGE_LIVE)):
            tile.clicked.connect(lambda p=page: self.navigate.emit(p))
            tile.setFixedHeight(150)
            row.addWidget(tile, 1)
        box.addLayout(row)
        return box

    def _build_activity(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 12)
        layout.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(Kicker("objects per day"))
        head.addStretch(1)
        self.activity_total = _label("", "MonoMuted")
        head.addWidget(self.activity_total)
        layout.addLayout(head)
        self.activity_chart = ActivityBars()
        layout.addWidget(self.activity_chart, 1)
        return card

    def _build_statistics(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)
        layout.addWidget(_label("Your statistics", "CardTitle"))
        body = QHBoxLayout()
        body.setSpacing(16)
        self.ring = RingChart("objects")
        self.ring.setMinimumSize(190, 190)
        body.addWidget(self.ring, 1)
        self.legend = QVBoxLayout()
        self.legend.setSpacing(6)
        legend_box = QVBoxLayout()
        legend_box.addStretch(1)
        legend_box.addLayout(self.legend)
        legend_box.addStretch(1)
        body.addLayout(legend_box, 1)
        layout.addLayout(body, 1)
        return card

    def _build_chips(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Card")
        panel.setFixedWidth(58)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 14, 0, 14)
        layout.setSpacing(10)
        caption = _label("SEEN", "MonoMuted")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption.setToolTip("Most detected classes across your history")
        layout.addWidget(caption)
        self.chip_list = QVBoxLayout()
        self.chip_list.setSpacing(8)
        layout.addLayout(self.chip_list)
        layout.addStretch(1)
        bell = QLabel()
        bell.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chips_icon = bell
        layout.addWidget(bell)
        return panel

    def _build_system_strip(self) -> QFrame:
        strip = QFrame()
        strip.setObjectName("CommandBar")
        row = QHBoxLayout(strip)
        row.setContentsMargins(16, 8, 8, 8)
        row.setSpacing(22)
        row.addWidget(Kicker("system"))
        self.sys_model = self._readout(row, "model")
        self.sys_status = self._readout(row, "status")
        self.sys_device = self._readout(row, "device")
        self.sys_gpu = self._readout(row, "gpu")
        row.addStretch(1)
        settings_btn = make_button("Settings", "settings", "ghost", "Change model, device and thresholds")
        settings_btn.clicked.connect(lambda: self.navigate.emit(PAGE_SETTINGS))
        row.addWidget(settings_btn)
        return strip

    @staticmethod
    def _readout(row: QHBoxLayout, name: str) -> QLabel:
        pair = QHBoxLayout()
        pair.setSpacing(8)
        pair.addWidget(_label(name, "MonoMuted"))
        value = _label("—", "Mono")
        pair.addWidget(value)
        row.addLayout(pair)
        return value

    # -- data ------------------------------------------------------------- #
    @staticmethod
    def _clear(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                DashboardPage._clear(item.layout())

    def refresh(self) -> None:
        history = self.ctx.manager.history
        stats = history.stats()
        images = [r for r in history.records if r.source_type == "image"]
        avg_ms = sum(r.processing_ms for r in images) / len(images) if images else 0
        self.image_tile.metric.setText(f"{stats['images']:,} runs · avg {avg_ms:.0f} ms" if images
                                       else "no runs yet")
        self.video_tile.metric.setText(f"{stats['videos']:,} videos · {stats['frames']:,} frm"
                                       if stats["videos"] else "no runs yet")
        self.live_tile.metric.setText(f"{stats['live']:,} sessions" if stats["live"] else "no sessions yet")

        # Recent runs
        self._clear(self.activity_list)
        records = history.recent(RECENT_ROWS)
        if not records:
            empty = QFrame()
            empty.setObjectName("ListRow")
            lay = QVBoxLayout(empty)
            lay.setContentsMargins(16, 14, 16, 14)
            lay.addWidget(_label("No runs yet", "CardTitle"))
            lay.addWidget(_label("Detect objects in an image, a video or your webcam and the runs show up here.",
                                 "Muted", wrap=True))
            self.activity_list.addWidget(empty)
        for record in records:
            row = RecentRow(record)
            row.clicked.connect(lambda: self.navigate.emit(PAGE_HISTORY))
            self.activity_list.addWidget(row)

        # Objects per day, last 14 days
        today = date.today()
        per_day = {today - timedelta(days=i): 0.0 for i in range(14)}
        for r in history.records:
            day = r.time.date()
            if day in per_day:
                per_day[day] += r.objects
        days = sorted(per_day)
        self.activity_chart.set_data([("today" if d == today else d.strftime("%d.%m"), per_day[d]) for d in days])
        self.activity_total.setText(f"{sum(per_day.values()):,.0f} in 14 days")

        # Statistics ring + legend
        segments = self.ring.set_data(stats["top_classes"])
        self._clear(self.legend)
        if not segments:
            self.legend.addWidget(_label("No detections yet", "Muted"))
        for name, value, color in segments:
            line = QHBoxLayout()
            line.setSpacing(8)
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {color};")
            line.addWidget(dot)
            line.addWidget(_label(name, "Mono"), 1)
            line.addWidget(_label(f"{value:,.0f}", "MonoMuted"))
            self.legend.addLayout(line)

        # Class chips
        self._clear(self.chip_list)
        top = list(stats["top_classes"].items())[:6]
        ids = {}
        for r in history.records:
            ids.update(getattr(r, "class_ids", {}) or {})
        t = styles.theme()
        for i, (name, count) in enumerate(top):
            color = t.feature if (i == 0 and not t.dark) else (t.accent if i == 0 else
                                                               class_color_hex(ids.get(name, i)))
            self.chip_list.addWidget(ClassChip(name, count, color, strong=(i == 0)), 0,
                                     Qt.AlignmentFlag.AlignHCenter)
        if not top:
            dash = _label("—", "MonoMuted")
            dash.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.chip_list.addWidget(dash)
        self._chips_icon.setPixmap(pixmap("activity", t.text_dim, 16))

    def refresh_system(self, *_args) -> None:
        s = self.ctx.settings
        self.sys_model.setText(self.ctx.model_display_name)
        self.sys_model.setToolTip(model_description(s.model_name))
        self.sys_status.setText(self.ctx.model_message)
        self.sys_device.setText(self.ctx.device_label(s.device))
        if self.ctx.devices is None:
            self.sys_gpu.setText("detecting…")
        else:
            gpus = self.ctx.gpu_labels
            self.sys_gpu.setText(gpus[0].split("· ", 1)[-1] if gpus else "none · cpu mode")

    def _set_greeting(self) -> None:
        t = styles.theme()
        self.greeting.setText(f"{_greeting()}, <span style='color:{t.text}; font-weight:600;'>operator</span>")

    def _on_theme(self) -> None:
        self._set_greeting()
        self.image_tile.refresh_theme()
        self.video_tile.refresh_theme()
        self.live_tile.refresh_theme()
        self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802
        self._set_greeting()
        super().showEvent(event)
