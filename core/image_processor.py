"""Image loading, validation and drawing of detections.

Images are loaded with Pillow (which also applies EXIF orientation so phone photos
appear upright) and fall back to OpenCV's decoder. Everything returns BGR uint8
arrays, the format used by OpenCV and Ultralytics.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from core.detector import Detection
from core.errors import InvalidImageError
from utils.file_handler import validate_extension

#: Hard cap to protect against decompression bombs / exhausting memory (≈ 16k × 11k).
MAX_PIXELS = 180_000_000
MIN_SIDE = 8

#: Class colours (RGB hex). The first eight are a colour-blind-checked categorical
#: order; class 0 ("person" in COCO) is blue. Colours repeat after 16 classes.
CLASS_COLORS_HEX: tuple[str, ...] = (
    "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
    "#22d3ee", "#a3e635", "#f472b6", "#facc15", "#60a5fa", "#fb923c", "#34d399", "#a8763e",
)


#: COCO ids of frequently seen classes, in palette order, so that the objects most
#: likely to appear together get clearly different colours: person, car, bus, truck,
#: bicycle, motorcycle, dog, cat, chair, cup, bottle, cell phone, laptop, tv, book, tie.
_PRIORITY_CLASSES = (0, 2, 5, 7, 1, 3, 16, 15, 56, 41, 39, 67, 63, 62, 73, 27)
_PRIORITY_SLOT = {cid: slot for slot, cid in enumerate(_PRIORITY_CLASSES)}


def class_color_hex(class_id: int) -> str:
    class_id = int(class_id)
    slot = _PRIORITY_SLOT.get(class_id, class_id)
    return CLASS_COLORS_HEX[slot % len(CLASS_COLORS_HEX)]


def class_color_bgr(class_id: int) -> tuple[int, int, int]:
    h = class_color_hex(class_id).lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_image(path: str | os.PathLike) -> np.ndarray:
    """Load and validate an image file, returning a BGR ``uint8`` array.

    Raises :class:`UnsupportedFormatError` for unknown extensions and
    :class:`InvalidImageError` for missing, corrupted or unusable files.
    """
    p = Path(path)
    if not p.exists():
        raise InvalidImageError(f"The file “{p.name}” does not exist.")
    if not p.is_file():
        raise InvalidImageError(f"“{p.name}” is not a file.")
    validate_extension(p, "image")
    if p.stat().st_size == 0:
        raise InvalidImageError(f"“{p.name}” is empty (0 bytes).")

    image = _load_with_pillow(p)
    if image is None:
        image = _load_with_opencv(p)
    if image is None:
        raise InvalidImageError(f"“{p.name}” could not be read. The file may be corrupted or "
                                "is not really an image.")

    h, w = image.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InvalidImageError(f"“{p.name}” is too small ({w}×{h} px).")
    return image


def _load_with_pillow(path: Path) -> np.ndarray | None:
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(path) as img:
            if img.width * img.height > MAX_PIXELS:
                raise InvalidImageError(f"“{path.name}” is too large ({img.width}×{img.height} px).")
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise InvalidImageError(f"“{path.name}” is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None
    except ImportError:
        # Ultralytics patches Image.open to retry unknown files with the optional HEIF
        # plugin; if that plugin cannot load (e.g. its DLL is blocked by Windows
        # application control) the file is simply not a readable image for us.
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _load_with_opencv(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths
    except OSError:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image if image is not None and image.size else None


def image_metadata(path: str | os.PathLike, image: np.ndarray) -> dict:
    p = Path(path)
    h, w = image.shape[:2]
    return {"name": p.name, "width": w, "height": h, "size_bytes": p.stat().st_size,
            "format": p.suffix.lstrip(".").upper()}


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _text_color(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    b, g, r = bgr
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return (20, 20, 20) if luminance > 150 else (255, 255, 255)


def draw_detections(
    image: np.ndarray,
    detections: Sequence[Detection],
    thickness: int = 2,
    show_labels: bool = True,
    show_confidence: bool = True,
) -> np.ndarray:
    """Return a copy of ``image`` with bounding boxes and labels drawn on it."""
    canvas = image.copy()
    if not detections:
        return canvas

    h, w = canvas.shape[:2]
    scale = max(h, w) / 1000.0
    line = max(1, int(round(thickness * max(0.6, scale))))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, 0.6 * max(0.75, scale))
    font_thickness = max(1, int(round(font_scale * 1.8)))
    pad = max(2, int(round(4 * max(0.7, scale))))

    # Draw larger boxes first so labels of small objects stay on top.
    for det in sorted(detections, key=lambda d: d.area, reverse=True):
        color = class_color_bgr(det.class_id)
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line, cv2.LINE_AA)

        if not show_labels:
            continue
        label = f"{det.class_name} {det.confidence:.2f}" if show_confidence else det.class_name
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        box_h = th + baseline + 2 * pad
        # Put the label above the box, or inside it if there is no room above.
        top = y1 - box_h if y1 - box_h >= 0 else y1
        left = min(max(0, x1 - line // 2), max(0, w - tw - 2 * pad))
        cv2.rectangle(canvas, (left, top), (left + tw + 2 * pad, top + box_h), color, -1, cv2.LINE_AA)
        cv2.putText(canvas, label, (left + pad, top + pad + th), font, font_scale,
                    _text_color(color), font_thickness, cv2.LINE_AA)
    return canvas


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
