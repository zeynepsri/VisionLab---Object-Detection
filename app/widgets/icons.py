"""Loads the SVG icons in ``assets/icons`` and recolours them for the current theme.

The SVGs use ``stroke="currentColor"``; we substitute a concrete colour and render
them with Qt's SVG renderer. Buttons registered with :func:`set_button_icon` are
recoloured automatically when the theme changes.
"""

from __future__ import annotations

import tempfile
import weakref
from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import QByteArray, QSize, Qt
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QAbstractButton

from app import styles
from utils.config import ICONS_DIR

_GENERATED_DIR = Path(tempfile.gettempdir()) / "visionlab_icons"


@lru_cache(maxsize=64)
def _svg_source(name: str) -> str:
    path = ICONS_DIR / f"{name}.svg"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        # Missing icon: draw a simple square rather than failing.
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
                'stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16"/></svg>')


@lru_cache(maxsize=512)
def pixmap(name: str, color: str, size: int = 20, ratio: float = 2.0) -> QPixmap:
    svg = _svg_source(name).replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    px = QPixmap(int(size * ratio), int(size * ratio))
    px.fill(Qt.GlobalColor.transparent)
    painter = QPainter(px)
    renderer.render(painter)
    painter.end()
    px.setDevicePixelRatio(ratio)
    return px


def icon(name: str, color: str | None = None, size: int = 20, checked_color: str | None = None) -> QIcon:
    t = styles.theme()
    ic = QIcon()
    ic.addPixmap(pixmap(name, color or t.text_muted, size), QIcon.Mode.Normal, QIcon.State.Off)
    ic.addPixmap(pixmap(name, t.text_dim, size), QIcon.Mode.Disabled, QIcon.State.Off)
    if checked_color:
        ic.addPixmap(pixmap(name, checked_color, size), QIcon.Mode.Normal, QIcon.State.On)
    return ic


def colored_svg_path(name: str, color: str) -> Path:
    """Write a recoloured SVG to a temp folder (for use in style sheets) and return its path."""
    _GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    path = _GENERATED_DIR / f"{name}_{color.lstrip('#')}.svg"
    if not path.exists():
        path.write_text(_svg_source(name).replace("currentColor", color), encoding="utf-8")
    return path


# role -> function(theme) -> (colour, checked colour)
_ROLES = {
    "muted": lambda t: (t.text_muted, None),
    "text": lambda t: (t.text, None),
    "accent": lambda t: (t.accent, None),
    "white": lambda t: ("#FFFFFF", None),
    "feature": lambda t: (t.feature_text, None),
    "nav": lambda t: (t.rail_text, t.rail_active),
    "danger": lambda t: (t.danger, None),
}

_registry: "weakref.WeakKeyDictionary[QAbstractButton, tuple[str, str, int]]" = weakref.WeakKeyDictionary()


def set_button_icon(button: QAbstractButton, name: str, role: str = "text", size: int = 18) -> None:
    """Give ``button`` a themed icon that follows theme changes."""
    _registry[button] = (name, role, size)
    _apply(button, name, role, size)


def _apply(button: QAbstractButton, name: str, role: str, size: int) -> None:
    color, checked = _ROLES.get(role, _ROLES["text"])(styles.theme())
    button.setIcon(icon(name, color, size, checked))
    button.setIconSize(QSize(size, size))


def refresh_icons() -> None:
    for button, (name, role, size) in list(_registry.items()):
        try:
            _apply(button, name, role, size)
        except RuntimeError:  # underlying C++ widget already deleted
            _registry.pop(button, None)
