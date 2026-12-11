"""About page: what VisionLab is, how detection works, technologies and licences."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.widgets.controls import Card, page_layout
from app.widgets.sidebar import LogoMark
from app.widgets.statistics_card import IconBadge
from utils.config import APP_TITLE, APP_VERSION

PIPELINE = (
    ("upload", "1 · Load", "The image, video frame or camera frame is read with Pillow/OpenCV and validated."),
    ("layers", "2 · Pre-process", "YOLO resizes and pads the frame to 640 px (letterbox) and normalises it."),
    ("cpu", "3 · Inference", "A single forward pass of the neural network predicts boxes, classes and scores."),
    ("zap", "4 · Filter", "Low-confidence boxes are removed and overlapping duplicates are merged (NMS / IoU)."),
    ("eye", "5 · Visualise", "Boxes and labels are drawn, and statistics and history are updated."),
)

STACK = (
    ("Python 3.11", "Application language"),
    ("PyQt6", "Desktop user interface and threading (QThread)"),
    ("Ultralytics YOLO", "Pretrained YOLO11 / YOLO26 / YOLOv8 detection models"),
    ("PyTorch", "Neural network runtime (CPU or CUDA GPU)"),
    ("OpenCV", "Video decoding/encoding, webcam capture and drawing"),
    ("NumPy", "Image arrays and numerical operations"),
    ("Matplotlib", "Statistics charts"),
    ("Pillow", "Robust image loading with EXIF orientation"),
)

SHORTCUTS = (
    ("Ctrl+1 … Ctrl+7", "Switch between pages"),
    ("Ctrl+O", "Open an image (Image Detection)"),
    ("Ctrl+D", "Detect objects (Image Detection)"),
    ("Ctrl+S", "Export the annotated image (Image Detection)"),
)


def _label(text: str, name: str | None = None, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


class AboutPage(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        root = page_layout(self, scrollable=True)

        hero = Card(margins=26)
        row = QHBoxLayout()
        row.setSpacing(20)
        row.addWidget(LogoMark(72), 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(6)
        text.addWidget(_label(APP_TITLE, "PageTitle"))
        text.addWidget(_label(f"Version {APP_VERSION}", "Badge", wrap=False), 0, Qt.AlignmentFlag.AlignLeft)
        text.addWidget(_label(
            "VisionLab is a desktop studio for object detection. It finds and labels everyday objects "
            "(people, vehicles, animals, furniture, electronics and more: the 80 classes of the COCO dataset) "
            "in photos, videos and live webcam streams, entirely on your own computer. No images leave your "
            "machine; the only network access is the one-time download of model weights.", "PageSubtitle"))
        row.addLayout(text, 1)
        hero.body.addLayout(row)
        root.addWidget(hero)

        how = Card("How detection works", "YOLO (“You Only Look Once”) detects all objects in a single pass")
        steps = QGridLayout()
        steps.setSpacing(14)
        for i, (icon_name, title, desc) in enumerate(PIPELINE):
            box = QVBoxLayout()
            box.setSpacing(6)
            box.addWidget(IconBadge(icon_name, 40))
            box.addWidget(_label(title, "CardTitle"))
            box.addWidget(_label(desc, "Muted"))
            box.addStretch(1)
            steps.addLayout(box, 0, i)
        how.body.addLayout(steps)
        root.addWidget(how)

        lower = QHBoxLayout()
        lower.setSpacing(16)
        stack = Card("Technology stack")
        for name, role in STACK:
            r = QHBoxLayout()
            r.addWidget(_label(name, wrap=False))
            r.addStretch(1)
            r.addWidget(_label(role, "Muted", wrap=False))
            stack.body.addLayout(r)
        lower.addWidget(stack, 1)

        right = QVBoxLayout()
        right.setSpacing(16)
        keys = Card("Keyboard shortcuts")
        for combo, action in SHORTCUTS:
            r = QHBoxLayout()
            r.addWidget(_label(combo, "Badge", wrap=False))
            r.addSpacing(10)
            r.addWidget(_label(action, "Muted"), 1)
            keys.body.addLayout(r)
        right.addWidget(keys)
        licences = Card("Licences & credits")
        licences.body.addWidget(_label(
            "Detection models and the Ultralytics library are © Ultralytics and licensed under AGPL-3.0. "
            "Interface icons are based on Feather Icons (MIT). VisionLab's own source code is provided for "
            "educational and portfolio purposes.", "Muted"))
        right.addWidget(licences)
        right.addStretch(1)
        lower.addLayout(right, 1)
        root.addLayout(lower)
        root.addStretch(1)
