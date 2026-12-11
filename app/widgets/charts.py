"""Matplotlib bar chart embedded in Qt, styled to match the active theme.

Design choices: one horizontal bar per class (easy to read long class names),
bars coloured with the same colour as that class's bounding boxes so the chart
and the image read as one system, values labelled at the bar ends in the text
colour, recessive axes, and hover tooltips.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PyQt6.QtGui import QCursor  # noqa: E402
from PyQt6.QtWidgets import QSizePolicy, QToolTip, QVBoxLayout, QWidget  # noqa: E402

from app import styles  # noqa: E402

OTHER_COLOR = "#6B7280"


class BarChart(QWidget):
    """Horizontal bar chart of ``{label: value}``; folds extra categories into "Other"."""

    def __init__(self, max_items: int = 8, empty_text: str = "No detections yet",
                 value_suffix: str = "", auto_height: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.max_items = max_items
        self.auto_height = auto_height  # grow/shrink with the number of bars
        self.empty_text = empty_text
        self.value_suffix = value_suffix
        self._data: dict[str, float] = {}
        self._colors: dict[str, str] = {}
        self._bars: list = []
        self._labels: list[str] = []

        self.figure = Figure(figsize=(4, 2.4), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.setMinimumHeight(150)
        self.render()

    def set_data(self, data: dict[str, float], colors: dict[str, str] | None = None) -> None:
        self._data = dict(data)
        self._colors = dict(colors or {})
        if self.auto_height:
            bars = min(len(self._data), self.max_items)
            self.setFixedHeight(110 if bars == 0 else 34 * bars + 36)
        self.render()

    def _items(self) -> list[tuple[str, float, str]]:
        ordered = sorted(self._data.items(), key=lambda kv: (-kv[1], kv[0]))
        accent = styles.theme().accent
        items = [(k, v, self._colors.get(k, accent)) for k, v in ordered]
        if len(items) > self.max_items:
            head = items[: self.max_items - 1]
            rest = sum(v for _, v, _ in items[self.max_items - 1:])
            items = head + [(f"Other ({len(items) - len(head)})", rest, OTHER_COLOR)]
        return items

    def render(self) -> None:
        t = styles.theme()
        fig = self.figure
        fig.clear()
        fig.set_facecolor(t.card)
        ax = fig.add_subplot(111)
        ax.set_facecolor(t.card)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=t.text_muted, labelsize=9, length=0)
        self._bars, self._labels = [], []

        items = self._items()
        if not items:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, self.empty_text, ha="center", va="center", color=t.text_dim,
                    fontsize=10, transform=ax.transAxes)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
            self.canvas.draw_idle()
            return

        labels = [name for name, _, _ in items]
        values = [value for _, value, _ in items]
        colors = [color for _, _, color in items]
        # Fixed-height charts reserve 5 slots so a single bar does not become a slab.
        slots = len(items) if self.auto_height else max(len(items), 5)
        positions = list(range(len(items)))
        bars = ax.barh(positions, values, height=0.56, color=colors, edgecolor=t.card, linewidth=2)
        ax.set_ylim(slots - 0.5, -0.5)
        ax.set_yticks(positions, labels=labels)
        for tick in ax.get_yticklabels():
            tick.set_color(t.text)
        vmax = max(values) if values else 1
        ax.set_xlim(0, vmax * 1.18 if vmax else 1)
        ax.xaxis.grid(True, color=t.border_soft, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelbottom=False)
        for bar, value in zip(bars, values):
            text = f"{value:g}{self.value_suffix}"
            ax.text(bar.get_width() + vmax * 0.02, bar.get_y() + bar.get_height() / 2, text,
                    va="center", ha="left", color=t.text, fontsize=9, fontfamily=["Consolas", "DejaVu Sans Mono"])
        self._bars, self._labels = list(bars), labels
        fig.tight_layout(pad=0.6)
        self.canvas.draw_idle()

    def _on_hover(self, event) -> None:
        if event.inaxes is None:
            QToolTip.hideText()
            return
        for bar, label in zip(self._bars, self._labels):
            if bar.contains(event)[0]:
                QToolTip.showText(QCursor.pos(), f"{label}: {bar.get_width():g}{self.value_suffix}", self)
                return
        QToolTip.hideText()
