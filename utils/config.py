"""Application configuration: paths, the model catalog and persisted user settings.

Settings are stored as JSON so they survive restarts. Everything here is free of
Qt so that it can be used (and tested) without a GUI.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "VisionLab"
APP_TITLE = "VisionLab – Object Detection Studio"
APP_VERSION = "1.0.0"

#: True when running as the packaged desktop app (PyInstaller) instead of from source.
FROZEN = bool(getattr(sys, "frozen", False))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: Read-only files shipped with the app (icons, bundled model). Inside a PyInstaller
#: build they are unpacked next to the executable (``sys._MEIPASS``).
RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
ASSETS_DIR = RESOURCE_ROOT / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
#: Weights shipped inside the installer so the app works offline from the first start.
BUNDLED_MODELS_DIR = RESOURCE_ROOT / "models"


def default_home() -> Path:
    """Where settings, history, logs, exports and downloaded models live.

    From source: the project folder. Installed app: ``%LOCALAPPDATA%\VisionLab``, because
    the installation folder may not be writable and is replaced on every update.
    """
    if not FROZEN:
        return PROJECT_ROOT
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / APP_NAME

logger = logging.getLogger("visionlab.config")


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AppPaths:
    """All filesystem locations used by the application.

    ``home`` holds user data (settings, history, logs, outputs). It defaults to the
    project folder and can be redirected with the ``VISIONLAB_HOME`` environment
    variable (used by the tests). Model weights always live in ``models_dir``.
    """

    home: Path
    models_dir: Path

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def outputs_dir(self) -> Path:
        return self.home / "outputs"

    @property
    def cache_dir(self) -> Path:
        """Scratch space for processed videos that have not been exported yet."""
        return self.outputs_dir / ".cache"

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def history_file(self) -> Path:
        return self.data_dir / "history.json"

    def ensure(self) -> "AppPaths":
        for directory in (self.models_dir, self.data_dir, self.logs_dir,
                          self.outputs_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> AppPaths:
    home = Path(os.environ.get("VISIONLAB_HOME", default_home()))
    models = Path(os.environ.get("VISIONLAB_MODELS_DIR", default_home() / "models"))
    return AppPaths(home=home, models_dir=models)


# --------------------------------------------------------------------------- #
# Model catalog
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelInfo:
    file: str
    display_name: str
    description: str


#: Pretrained COCO models offered in the UI. Weights are downloaded on first use.
#: Add an entry here (or a custom .pt file in Settings) to make a model selectable.
MODEL_CATALOG: tuple[ModelInfo, ...] = (
    ModelInfo("yolo11n.pt", "YOLO11 Nano", "Fastest · 2.6M params · ideal for CPU and live video"),
    ModelInfo("yolo11s.pt", "YOLO11 Small", "Balanced speed and accuracy · 9.4M params"),
    ModelInfo("yolo11m.pt", "YOLO11 Medium", "More accurate · 20.1M params · GPU recommended"),
    ModelInfo("yolo26n.pt", "YOLO26 Nano", "Newest generation · NMS-free · lightweight"),
    ModelInfo("yolo26s.pt", "YOLO26 Small", "Newest generation · balanced"),
    ModelInfo("yolov8n.pt", "YOLOv8 Nano", "Previous generation · widely used baseline"),
)

DEFAULT_MODEL = "yolo11n.pt"


def model_display_name(model: str) -> str:
    """Human readable name for a catalog file name or a custom weights path."""
    for info in MODEL_CATALOG:
        if info.file == model:
            return info.display_name
    return Path(model).name


def model_description(model: str) -> str:
    for info in MODEL_CATALOG:
        if info.file == model:
            return info.description
    return f"Custom model · {model}"


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
DEFAULT_THEME = "Studio Light"
THEME_NAMES = ("Studio Light", "Studio Maroon", "Studio Graphite")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class AppSettings:
    model_name: str = DEFAULT_MODEL
    custom_models: list[str] = field(default_factory=list)
    confidence: float = 0.25
    iou: float = 0.45
    device: str = "auto"  # "auto", "cpu" or "cuda:<index>"
    theme: str = DEFAULT_THEME
    export_dir: str = ""  # empty -> <home>/outputs
    box_thickness: int = 2
    show_labels: bool = True
    show_confidence: bool = True
    auto_download: bool = True

    def validated(self) -> "AppSettings":
        """Return a copy with every value coerced into its valid range."""
        defaults = AppSettings()
        s = AppSettings(**asdict(self))
        try:
            s.confidence = round(_clamp(float(s.confidence), 0.01, 1.0), 2)
        except (TypeError, ValueError):
            s.confidence = defaults.confidence
        try:
            s.iou = round(_clamp(float(s.iou), 0.05, 1.0), 2)
        except (TypeError, ValueError):
            s.iou = defaults.iou
        try:
            s.box_thickness = int(_clamp(int(s.box_thickness), 1, 8))
        except (TypeError, ValueError):
            s.box_thickness = defaults.box_thickness
        if not isinstance(s.model_name, str) or not s.model_name.strip():
            s.model_name = defaults.model_name
        if not isinstance(s.custom_models, list):
            s.custom_models = []
        s.custom_models = [str(m) for m in s.custom_models if str(m).strip()]
        if not isinstance(s.device, str) or not (
            s.device in ("auto", "cpu") or s.device.startswith("cuda:")
        ):
            s.device = defaults.device
        for name in ("show_labels", "show_confidence", "auto_download"):
            setattr(s, name, bool(getattr(s, name)))
        if s.theme not in THEME_NAMES:  # unknown or from an older version
            s.theme = defaults.theme
        if not isinstance(s.export_dir, str):
            s.export_dir = ""
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppSettings":
        """Build settings from a dict, ignoring unknown keys and repairing bad values."""
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in (data or {}).items() if k in known}
        try:
            return cls(**clean).validated()
        except TypeError:
            return cls()


class SettingsStore:
    """Loads and saves :class:`AppSettings` as JSON."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("settings file does not contain an object")
            return AppSettings.from_dict(data)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read settings from %s (%s); using defaults", self.path, exc)
            return AppSettings()

    def save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings.validated().to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.path)  # atomic on the same volume
