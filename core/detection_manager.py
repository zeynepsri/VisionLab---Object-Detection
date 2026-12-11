"""Central detection service: shared detector, settings, statistics and history.

The manager is Qt-free. The GUI wraps it in :class:`app.app_context.AppContext`,
which turns state changes into Qt signals.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from core.detector import DetectionResult, ObjectDetector
from utils.config import AppPaths, AppSettings, SettingsStore
from utils.logger import get_logger

logger = get_logger("manager")

MAX_HISTORY = 1000


# --------------------------------------------------------------------------- #
# Statistics over many frames
# --------------------------------------------------------------------------- #
class DetectionAccumulator:
    """Aggregates per-frame results for videos and live sessions.

    ``class_peaks`` holds the largest number of simultaneous objects seen per class,
    a reasonable estimate of how many distinct objects appeared (a person visible in
    300 frames counts once, not 300 times).
    """

    def __init__(self) -> None:
        self.frames = 0
        self.total_detections = 0
        self.class_totals: Counter[str] = Counter()
        self.class_peaks: dict[str, int] = {}
        self.class_ids: dict[str, int] = {}
        self.peak_objects = 0
        self.last_objects = 0
        self._inference_ms_sum = 0.0

    def update(self, result: DetectionResult) -> None:
        self.frames += 1
        self.total_detections += result.total
        self.last_objects = result.total
        self.peak_objects = max(self.peak_objects, result.total)
        self._inference_ms_sum += result.inference_ms
        counts = result.counts_by_class
        self.class_totals.update(counts)
        for name, count in counts.items():
            if count > self.class_peaks.get(name, 0):
                self.class_peaks[name] = count
        self.class_ids.update(result.class_ids)

    @property
    def avg_inference_ms(self) -> float:
        return self._inference_ms_sum / self.frames if self.frames else 0.0

    @property
    def estimated_objects(self) -> int:
        return sum(self.class_peaks.values())

    @property
    def peaks_sorted(self) -> dict[str, int]:
        return dict(sorted(self.class_peaks.items(), key=lambda kv: (-kv[1], kv[0])))


# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #
@dataclass
class DetectionRecord:
    source_type: str  # "image", "video" or "live"
    source_name: str
    objects: int
    counts_by_class: dict[str, int] = field(default_factory=dict)
    total_detections: int = 0
    frames: int = 1
    processing_ms: float = 0.0
    duration_s: float = 0.0
    model: str = ""
    output_path: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def time(self) -> datetime:
        try:
            return datetime.fromisoformat(self.timestamp)
        except ValueError:
            return datetime.now()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DetectionRecord":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class HistoryStore:
    """Detection history persisted as a JSON list (newest last)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: list[DetectionRecord] = []
        self._lock = threading.Lock()
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.records = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.records = [DetectionRecord.from_dict(r) for r in raw if isinstance(r, dict)]
        except (OSError, ValueError, TypeError) as exc:
            backup = self.path.with_suffix(".corrupt.json")
            logger.warning("History file unreadable (%s); moved to %s", exc, backup)
            try:
                self.path.replace(backup)
            except OSError:
                pass
            self.records = []

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([r.to_dict() for r in self.records], indent=1), encoding="utf-8")
            tmp.replace(self.path)

    def add(self, record: DetectionRecord) -> DetectionRecord:
        self.records.append(record)
        if len(self.records) > MAX_HISTORY:
            self.records = self.records[-MAX_HISTORY:]
        self.save()
        return record

    def replace(self, record: DetectionRecord) -> bool:
        """Replace the record with the same id (e.g. after re-running detection). Returns success."""
        for i, existing in enumerate(self.records):
            if existing.id == record.id:
                self.records[i] = record
                self.save()
                return True
        return False

    def get(self, record_id: str) -> DetectionRecord | None:
        return next((r for r in self.records if r.id == record_id), None)

    def set_output_path(self, record_id: str, output_path: str) -> None:
        record = self.get(record_id)
        if record is not None:
            record.output_path = output_path
            self.save()

    def clear(self) -> None:
        self.records = []
        self.save()

    def recent(self, limit: int = 10) -> list[DetectionRecord]:
        return list(reversed(self.records[-limit:]))

    def stats(self) -> dict:
        counts = Counter(r.source_type for r in self.records)
        classes: Counter[str] = Counter()
        for r in self.records:
            classes.update(r.counts_by_class)
        return {
            "images": counts.get("image", 0),
            "videos": counts.get("video", 0),
            "live": counts.get("live", 0),
            "objects": sum(r.objects for r in self.records),
            "frames": sum(r.frames for r in self.records),
            "top_classes": dict(classes.most_common()),
        }


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #
class DetectionManager:
    """Owns the settings, the history and a lazily loaded, shared detector."""

    def __init__(self, paths: AppPaths):
        self.paths = paths.ensure()
        self._settings_store = SettingsStore(paths.settings_file)
        self.settings: AppSettings = self._settings_store.load()
        self.history = HistoryStore(paths.history_file)
        self._detector: ObjectDetector | None = None
        self._lock = threading.Lock()
        self._listeners: list[Callable[[str, str], None]] = []

    # -- settings --------------------------------------------------------- #
    def save_settings(self, settings: AppSettings) -> None:
        old = self.settings
        self.settings = settings.validated()
        self._settings_store.save(self.settings)
        if (old.model_name, old.device, old.auto_download) != (
                self.settings.model_name, self.settings.device, self.settings.auto_download):
            self.invalidate_detector()

    @property
    def export_dir(self) -> Path:
        return Path(self.settings.export_dir) if self.settings.export_dir else self.paths.outputs_dir

    # -- detector --------------------------------------------------------- #
    def add_status_listener(self, callback: Callable[[str, str], None]) -> None:
        """``callback(state, message)`` with state in loading/ready/error. May run on any thread."""
        self._listeners.append(callback)

    def _notify(self, state: str, message: str) -> None:
        for callback in list(self._listeners):
            try:
                callback(state, message)
            except Exception:  # a listener must never break detection
                logger.exception("Status listener failed")

    @property
    def detector(self) -> ObjectDetector | None:
        """The current detector if one has been created (it may not be loaded yet)."""
        return self._detector

    def invalidate_detector(self) -> None:
        # No lock on purpose: called from the GUI thread, it must never wait for a model
        # load in progress. Rebinding an attribute is atomic; get_detector() compares
        # the detector against the current settings anyway.
        self._detector = None
        self._notify("idle", "Model will load when needed")

    def get_detector(self) -> ObjectDetector:
        """Return a loaded detector for the current settings (blocking; call from a worker)."""
        with self._lock:
            s = self.settings
            det = self._detector
            if det is None or det.model_name != s.model_name or det.requested_device != s.device:
                det = ObjectDetector(s.model_name, self.paths.models_dir, s.device, s.auto_download)
                self._detector = det
            if det.is_loaded:
                return det
            self._notify("loading", f"Loading {Path(s.model_name).name}…")
            try:
                det.load()
            except Exception as exc:
                self._detector = None
                self._notify("error", getattr(exc, "message", str(exc)))
                raise
            self._notify("ready", det.device_warning or "")
            return det

    def draw_options(self) -> dict:
        s = self.settings
        return {"thickness": s.box_thickness, "show_labels": s.show_labels,
                "show_confidence": s.show_confidence}
