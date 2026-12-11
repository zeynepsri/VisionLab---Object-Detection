"""File-type validation, output naming and export helpers.

All writes go through ``numpy.tofile`` / ``shutil`` so that paths containing
non-ASCII characters work on Windows (``cv2.imwrite`` does not support them).
"""

from __future__ import annotations

import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.errors import ExportError, UnsupportedFormatError

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg"})
IMAGE_EXPORT_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def file_extension(path: str | os.PathLike) -> str:
    return Path(path).suffix.lower()


def is_image_file(path: str | os.PathLike) -> bool:
    return file_extension(path) in IMAGE_EXTENSIONS


def is_video_file(path: str | os.PathLike) -> bool:
    return file_extension(path) in VIDEO_EXTENSIONS


def _dialog_filter(label: str, extensions: frozenset[str]) -> str:
    patterns = " ".join(f"*{ext}" for ext in sorted(extensions))
    return f"{label} ({patterns})"


def image_dialog_filter() -> str:
    return _dialog_filter("Images", IMAGE_EXTENSIONS) + ";;All files (*)"


def video_dialog_filter() -> str:
    return _dialog_filter("Videos", VIDEO_EXTENSIONS) + ";;All files (*)"


def validate_extension(path: str | os.PathLike, kind: str) -> Path:
    """Raise :class:`UnsupportedFormatError` unless ``path`` has an extension of ``kind``."""
    allowed = IMAGE_EXTENSIONS if kind == "image" else VIDEO_EXTENSIONS
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in allowed:
        shown = ext or "(no extension)"
        raise UnsupportedFormatError(
            f"“{p.name}” is not a supported {kind} file ({shown}).\n"
            f"Supported formats: {', '.join(sorted(e.lstrip('.') for e in allowed))}."
        )
    return p


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_stem(name: str) -> str:
    """Make a file stem safe for every filesystem while keeping it readable."""
    stem = re.sub(r"[^\w\-]+", "_", Path(name).stem, flags=re.UNICODE).strip("_")
    return stem or "output"


def unique_path(path: Path) -> Path:
    """Return ``path`` or, if it exists, ``name_1.ext``, ``name_2.ext``…"""
    path = Path(path)
    if not path.exists():
        return path
    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def build_output_path(directory: Path, source_name: str, suffix: str = "_detected", ext: str = ".jpg") -> Path:
    """E.g. ``outputs/street_detected_20261209_101500.jpg`` (never overwrites)."""
    if not ext.startswith("."):
        ext = "." + ext
    name = f"{safe_stem(source_name)}{suffix}_{timestamp()}{ext}"
    return unique_path(Path(directory) / name)


def ensure_directory(directory: Path) -> Path:
    """Create ``directory`` if needed and verify that it is writable."""
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"The folder “{directory}” could not be created: {exc.strerror or exc}.") from exc
    if not directory.is_dir():
        raise ExportError(f"“{directory}” is not a folder.")
    if not os.access(directory, os.W_OK):
        raise ExportError(f"You do not have permission to write to “{directory}”.")
    return directory


def save_image(image: np.ndarray, path: str | os.PathLike) -> Path:
    """Encode a BGR image and write it to ``path`` (format taken from the extension)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in IMAGE_EXPORT_EXTENSIONS:
        raise ExportError(
            f"Images can be exported as {', '.join(sorted(e.lstrip('.') for e in IMAGE_EXPORT_EXTENSIONS))}, "
            f"not “{ext or 'no extension'}”."
        )
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ExportError("There is no image to export.")
    ensure_directory(path.parent)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        raise ExportError(f"The image could not be encoded as {ext}.")
    try:
        buffer.tofile(str(path))
    except OSError as exc:
        raise ExportError(f"The image could not be written to “{path}”: {exc.strerror or exc}.") from exc
    return path


def copy_file(source: str | os.PathLike, destination: str | os.PathLike) -> Path:
    """Copy a file, reporting failures as :class:`ExportError`."""
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise ExportError(f"The file to export no longer exists: “{source}”.")
    ensure_directory(destination.parent)
    try:
        shutil.copy2(source, destination)
    except shutil.SameFileError:
        return destination
    except OSError as exc:
        raise ExportError(f"The file could not be saved to “{destination}”: {exc.strerror or exc}.") from exc
    return destination


def clear_directory(directory: Path) -> int:
    """Delete the files inside ``directory`` (not the folder). Returns the number removed."""
    removed = 0
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    for item in directory.iterdir():
        try:
            if item.is_file():
                item.unlink()
                removed += 1
        except OSError:
            pass  # file may still be in use; it will be retried next start
    return removed


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
