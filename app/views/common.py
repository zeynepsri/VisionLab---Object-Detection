"""Helpers shared by the views."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices

PAGE_DASHBOARD, PAGE_IMAGE, PAGE_VIDEO, PAGE_LIVE, PAGE_HISTORY, PAGE_SETTINGS, PAGE_ABOUT = range(7)


def relative_time(when: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now()
    seconds = (now - when).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400 and now.date() == when.date():
        return f"{int(seconds // 3600)} h ago"
    if (now.date() - when.date()).days == 1:
        return "yesterday"
    return when.strftime("%d %b %Y")


def open_path(path: str | Path) -> bool:
    """Open a file or folder with the system's default application."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def is_openable_output(path: str | Path) -> bool:
    """True for an existing image or video file, the only things VisionLab exports.

    The history file can be edited outside the app, so its paths are not trusted:
    handing e.g. an ``.exe`` or ``.bat`` to the system would run it.
    """
    from utils.file_handler import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

    p = Path(path)
    return p.is_file() and p.suffix.lower() in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)


def reveal_folder(path: str | Path) -> bool:
    p = Path(path)
    return open_path(p if p.is_dir() else p.parent)


def populate_model_combo(combo, current: str, custom_models: list[str]) -> None:
    """Fill a QComboBox with the model catalog plus custom models; select ``current``."""
    from PyQt6.QtCore import Qt

    from utils.config import MODEL_CATALOG, model_description

    tip = Qt.ItemDataRole.ToolTipRole

    combo.blockSignals(True)
    combo.clear()
    for info in MODEL_CATALOG:
        combo.addItem(info.display_name, info.file)
        combo.setItemData(combo.count() - 1, info.description, tip)
    for path in custom_models:
        combo.addItem(f"Custom · {Path(path).name}", path)
        combo.setItemData(combo.count() - 1, model_description(path), tip)
    if combo.findData(current) < 0:
        combo.addItem(Path(current).name, current)
    combo.setCurrentIndex(combo.findData(current))
    combo.blockSignals(False)
