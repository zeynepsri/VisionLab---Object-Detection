"""YOLO object detector built on the Ultralytics API.

The detector is deliberately free of Qt: workers call it from background threads.
Ultralytics (and therefore PyTorch) is imported lazily inside :meth:`ObjectDetector.load`
so the GUI can start instantly while the heavy import happens off the GUI thread.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.errors import DependencyError, InvalidImageError, ModelDownloadError, ModelLoadError
from utils.logger import get_logger

logger = get_logger("detector")

# Privacy and supply-chain hardening, applied before Ultralytics is first imported:
# - YOLO_OFFLINE stops Ultralytics' usage analytics (sent to Google Analytics by default),
#   its PyPI update checks and its DNS reachability probes. Weight downloads still work.
# - YOLO_AUTOINSTALL=false stops Ultralytics from pip-installing packages at runtime.
# Both are defaults only; set the variables yourself to override them.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def _disable_ultralytics_analytics() -> None:
    """Belt and braces: switch the analytics client off even if the variables were overridden."""
    try:
        from ultralytics.utils import events
        events.events.enabled = False
    except Exception:  # noqa: BLE001 - layout differs between Ultralytics versions
        pass


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Detection:
    """A single detected object. ``bbox`` is ``(x1, y1, x2, y2)`` in pixels."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


@dataclass
class DetectionResult:
    """All detections for one image/frame plus timing information."""

    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    image_size: tuple[int, int] = (0, 0)  # (width, height)
    model_name: str = ""

    @property
    def total(self) -> int:
        return len(self.detections)

    @property
    def counts_by_class(self) -> dict[str, int]:
        """``{class_name: count}`` ordered from most to least frequent."""
        return dict(Counter(d.class_name for d in self.detections).most_common())

    @property
    def class_ids(self) -> dict[str, int]:
        """``{class_name: class_id}`` for the classes present (used for colours)."""
        return {d.class_name: d.class_id for d in self.detections}

    def filtered(self, min_confidence: float) -> "DetectionResult":
        return DetectionResult(filter_by_confidence(self.detections, min_confidence),
                               self.inference_ms, self.image_size, self.model_name)


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested without a model)
# --------------------------------------------------------------------------- #
def _class_name(names: Mapping[int, str] | Sequence[str], class_id: int) -> str:
    try:
        return str(names[class_id])
    except (KeyError, IndexError, TypeError):
        return f"class_{class_id}"


def extract_detections(
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    class_ids: np.ndarray,
    names: Mapping[int, str] | Sequence[str],
    image_size: tuple[int, int] | None = None,
) -> list[Detection]:
    """Convert raw model outputs into :class:`Detection` objects.

    Coordinates are rounded to integers and, when ``image_size`` (w, h) is given,
    clipped to the image. Degenerate boxes (zero width/height) are dropped.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    confs = np.asarray(confidences, dtype=np.float32).reshape(-1)
    classes = np.asarray(class_ids).reshape(-1).astype(int)
    if not (len(boxes) == len(confs) == len(classes)):
        raise ValueError(
            f"Mismatched detection arrays: {len(boxes)} boxes, {len(confs)} scores, {len(classes)} classes"
        )

    if image_size is not None:
        width, height = image_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)

    detections: list[Detection] = []
    for (x1, y1, x2, y2), conf, cls in zip(boxes, confs, classes):
        box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append(Detection(int(cls), _class_name(names, int(cls)), float(conf), box))
    return detections


def filter_by_confidence(detections: Sequence[Detection], threshold: float) -> list[Detection]:
    """Keep detections with ``confidence >= threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Confidence threshold must be between 0 and 1, got {threshold}")
    return [d for d in detections if d.confidence >= threshold]


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # torch missing or broken CUDA install
        return False


def gpu_names() -> list[str]:
    if not cuda_available():
        return []
    import torch
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def available_devices() -> list[tuple[str, str]]:
    """``(device_id, label)`` pairs for the device selector."""
    devices = [("auto", "Auto (GPU if available)"), ("cpu", "CPU")]
    devices += [(f"cuda:{i}", f"GPU {i} · {name}") for i, name in enumerate(gpu_names())]
    return devices


def resolve_device(requested: str) -> tuple[str, str | None]:
    """Turn a device preference into a concrete device.

    Returns ``(device, warning)``; ``warning`` is set when a requested GPU is not
    available and the detector falls back to the CPU.
    """
    requested = (requested or "auto").strip().lower()
    if requested == "cpu":
        return "cpu", None
    if requested == "auto":
        return ("cuda:0" if cuda_available() else "cpu"), None
    if requested.startswith("cuda"):
        if not cuda_available():
            return "cpu", ("No CUDA-capable GPU is available to PyTorch, so detection runs on the CPU. "
                           "Install a CUDA build of PyTorch to use your GPU.")
        import torch
        try:
            index = int(requested.split(":", 1)[1]) if ":" in requested else 0
        except ValueError:
            index = 0
        if index >= torch.cuda.device_count():
            return "cpu", f"GPU {index} was not found, so detection runs on the CPU."
        return f"cuda:{index}", None
    return "cpu", f"Unknown device “{requested}”; using the CPU."


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class ObjectDetector:
    """Thread-safe wrapper around an Ultralytics YOLO model."""

    def __init__(self, model_name: str, models_dir: Path, device: str = "auto", allow_download: bool = True):
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self.requested_device = device
        self.allow_download = allow_download
        self.device: str = "cpu"
        self.device_warning: str | None = None
        self.class_names: dict[int, str] = {}
        self.load_time_s: float = 0.0
        self._model = None
        self._lock = threading.Lock()

    # -- loading ---------------------------------------------------------- #
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_custom(self) -> bool:
        p = Path(self.model_name)
        return p.is_absolute() or len(p.parts) > 1

    def weights_path(self) -> Path:
        return Path(self.model_name) if self.is_custom else self.models_dir / self.model_name

    def load(self) -> "ObjectDetector":
        """Load weights (downloading them if necessary). Safe to call repeatedly."""
        with self._lock:
            if self._model is not None:
                return self
            start = time.perf_counter()
            weights = self.weights_path()
            if not weights.exists() and not self.is_custom:
                self._copy_bundled(weights)
            if not weights.exists():
                if self.is_custom:
                    raise ModelLoadError(f"The model file “{weights}” does not exist. "
                                         "Select another model in Settings.")
                if not self.allow_download:
                    raise ModelLoadError(
                        f"The weights for {self.model_name} are not in the models folder and automatic "
                        "download is disabled. Enable it in Settings or place the .pt file in "
                        f"“{self.models_dir}”.")
                self._download(weights)

            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise DependencyError("The 'ultralytics' package is not installed. "
                                      "Run: pip install -r requirements.txt", details=str(exc)) from exc

            _disable_ultralytics_analytics()
            try:
                model = YOLO(str(weights))
            except Exception as exc:
                logger.exception("Failed to load weights %s", weights)
                raise ModelLoadError(
                    f"“{weights.name}” could not be loaded. The file may be corrupted or not a YOLO "
                    f"detection model. Delete it from the models folder to download it again.",
                    details=str(exc)) from exc

            if getattr(model, "task", "detect") != "detect":
                raise ModelLoadError(f"“{weights.name}” is a {model.task} model; VisionLab needs a "
                                     "detection model.")

            self.device, self.device_warning = resolve_device(self.requested_device)
            self._warmup(model)
            self._model = model
            self.class_names = {int(k): str(v) for k, v in dict(model.names).items()}
            self.load_time_s = time.perf_counter() - start
            logger.info("Loaded %s on %s in %.2fs (%d classes)", weights.name, self.device,
                        self.load_time_s, len(self.class_names))
            return self

    def _copy_bundled(self, weights: Path) -> None:
        """Use weights shipped with the installed app, if any (works offline)."""
        from utils.config import BUNDLED_MODELS_DIR, FROZEN

        if not FROZEN:  # from source, models/ is the regular models folder
            return

        bundled = BUNDLED_MODELS_DIR / weights.name
        if bundled.is_file() and bundled.resolve() != weights.resolve():
            try:
                weights.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(bundled, weights)
                logger.info("Copied bundled weights %s", weights.name)
            except OSError:
                logger.exception("Could not copy bundled weights %s", bundled)

    def _download(self, weights: Path) -> None:
        logger.info("Downloading %s to %s", self.model_name, weights.parent)
        try:
            weights.parent.mkdir(parents=True, exist_ok=True)
            from ultralytics.utils.downloads import attempt_download_asset
            downloaded = Path(attempt_download_asset(weights))
            if downloaded.exists() and downloaded.resolve() != weights.resolve():
                downloaded.replace(weights)
        except ImportError as exc:
            raise DependencyError("The 'ultralytics' package is not installed. "
                                  "Run: pip install -r requirements.txt", details=str(exc)) from exc
        except Exception as exc:
            logger.exception("Download of %s failed", self.model_name)
            raise ModelDownloadError(self._download_help(), details=str(exc)) from exc
        if not weights.exists() or weights.stat().st_size < 100_000:
            raise ModelDownloadError(self._download_help())

    def _download_help(self) -> str:
        return (f"The model weights “{self.model_name}” could not be downloaded. Check your internet "
                "connection and try again, or download the file manually from "
                "https://github.com/ultralytics/assets/releases and place it in "
                f"“{self.models_dir}”.")

    def _warmup(self, model) -> None:
        """Run one tiny inference; fall back to CPU if the GPU fails."""
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            model.predict(dummy, device=self.device, verbose=False)
        except Exception as exc:
            if self.device == "cpu":
                raise ModelLoadError("The model failed its first test inference.", details=str(exc)) from exc
            logger.warning("Warm-up on %s failed (%s); falling back to CPU", self.device, exc)
            self.device_warning = f"The GPU could not be used ({exc}); detection runs on the CPU."
            self.device = "cpu"
            model.predict(dummy, device="cpu", verbose=False)

    # -- inference -------------------------------------------------------- #
    def detect(self, image: np.ndarray, confidence: float = 0.25, iou: float = 0.45,
               max_detections: int = 300) -> DetectionResult:
        """Detect objects in a BGR image (as returned by OpenCV)."""
        image = _ensure_bgr(image)
        if not 0.0 <= confidence <= 1.0 or not 0.0 <= iou <= 1.0:
            raise ValueError("confidence and iou must be between 0 and 1")
        if self._model is None:
            self.load()

        height, width = image.shape[:2]
        with self._lock:
            start = time.perf_counter()
            results = self._model.predict(image, conf=confidence, iou=iou, device=self.device,
                                          max_det=max_detections, verbose=False)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: list[Detection] = []
        boxes = results[0].boxes if results else None
        if boxes is not None and len(boxes):
            detections = extract_detections(
                boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
                self.class_names, image_size=(width, height))
            detections = filter_by_confidence(detections, confidence)
            detections.sort(key=lambda d: d.confidence, reverse=True)
        return DetectionResult(detections, elapsed_ms, (width, height), self.model_name)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise InvalidImageError("The image is empty or could not be read.")
    if image.dtype != np.uint8:
        raise InvalidImageError(f"Unsupported pixel type {image.dtype}; expected 8-bit images.")
    if image.ndim == 2:
        return np.ascontiguousarray(np.stack([image] * 3, axis=-1))
    if image.ndim == 3 and image.shape[2] == 4:
        return np.ascontiguousarray(image[:, :, :3])
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise InvalidImageError(f"Unsupported image shape {image.shape}.")
