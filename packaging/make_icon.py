"""Render the VisionLab logo into a multi-size Windows icon (assets/icons/app.ico).

    python packaging/make_icon.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt  # noqa: E402
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPainter  # noqa: E402
from PyQt6.QtSvg import QSvgRenderer  # noqa: E402

CORAL = "#E0584B"
SIZES = (16, 24, 32, 48, 64, 128, 256)


def render(size: int) -> Image.Image:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(CORAL))
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.24, size * 0.24)
    svg = (ROOT / "assets" / "icons" / "logo.svg").read_text(encoding="utf-8")
    svg = svg.replace("currentColor", "#FFFFFF").replace('stroke-width="2"', 'stroke-width="2.2"')
    mark = size * 0.62
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF((size - mark) / 2, (size - mark) / 2, mark, mark))
    p.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(data))).convert("RGBA")


def main() -> None:
    app = QGuiApplication(sys.argv)  # noqa: F841 - needed for QPainter/fonts
    images = [render(s) for s in SIZES]
    out = ROOT / "assets" / "icons" / "app.ico"
    images[-1].save(out, format="ICO", sizes=[(s, s) for s in SIZES], append_images=images[:-1])
    images[-1].save(ROOT / "assets" / "icons" / "app.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
