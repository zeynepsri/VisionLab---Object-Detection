"""Settings persistence, history storage and the detection manager."""

from __future__ import annotations

import json

import pytest

from core.detection_manager import DetectionManager, DetectionRecord, HistoryStore
from core.errors import ModelLoadError
from utils.config import AppPaths, AppSettings, SettingsStore, get_paths


def test_settings_validation_clamps_and_repairs():
    s = AppSettings(confidence=7, iou=-1, box_thickness=50, device="tpu", model_name="  ").validated()
    assert s.confidence == 1.0 and s.iou == 0.05 and s.box_thickness == 8
    assert s.device == "auto" and s.model_name == "yolo11n.pt"
    assert AppSettings(confidence="abc").validated().confidence == 0.25


def test_settings_from_dict_ignores_unknown_keys():
    s = AppSettings.from_dict({"confidence": 0.6, "unknown": 1, "device": "cuda:0"})
    assert s.confidence == 0.6 and s.device == "cuda:0"


def test_settings_store_round_trip_and_corruption(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    assert store.load() == AppSettings()  # no file yet -> defaults
    store.save(AppSettings(confidence=0.5, theme="Studio Graphite", custom_models=["C:/m.pt"]))
    loaded = store.load()
    assert loaded.confidence == 0.5 and loaded.theme == "Studio Graphite" and loaded.custom_models == ["C:/m.pt"]
    (tmp_path / "settings.json").write_text("{ not json", encoding="utf-8")
    assert store.load() == AppSettings()


def test_history_store_persists_and_aggregates(tmp_path):
    path = tmp_path / "history.json"
    store = HistoryStore(path)
    store.add(DetectionRecord("image", "a.jpg", 3, {"person": 2, "dog": 1}))
    rec = store.add(DetectionRecord("video", "b.mp4", 2, {"person": 2}, total_detections=40, frames=20))
    store.add(DetectionRecord("live", "Camera 0", 1, {"cup": 1}, frames=100))

    reloaded = HistoryStore(path)
    assert [r.source_name for r in reloaded.recent(2)] == ["Camera 0", "b.mp4"]
    stats = reloaded.stats()
    assert (stats["images"], stats["videos"], stats["live"]) == (1, 1, 1)
    assert stats["objects"] == 6 and stats["frames"] == 121
    assert list(stats["top_classes"]) == ["person", "dog", "cup"]

    rec.objects = 5
    assert reloaded.replace(rec)
    reloaded.set_output_path(rec.id, "C:/out/b_detected.mp4")
    assert not reloaded.replace(DetectionRecord("image", "unknown.jpg", 0))  # unknown id
    again = HistoryStore(path)
    assert again.get(rec.id).output_path == "C:/out/b_detected.mp4"
    assert again.get(rec.id).objects == 5
    again.clear()
    assert HistoryStore(path).records == []


def test_corrupted_history_is_backed_up(tmp_path):
    path = tmp_path / "history.json"
    path.write_text("[{broken", encoding="utf-8")
    store = HistoryStore(path)
    assert store.records == []
    assert (tmp_path / "history.corrupt.json").exists()


def test_manager_reports_model_errors(tmp_path):
    manager = DetectionManager(AppPaths(home=tmp_path, models_dir=tmp_path / "models"))
    events = []
    manager.add_status_listener(lambda state, msg: events.append(state))
    settings = AppSettings(model_name=str(tmp_path / "missing.pt"))
    manager.save_settings(settings)
    with pytest.raises(ModelLoadError):
        manager.get_detector()
    assert events[-2:] == ["loading", "error"]
    assert manager.detector is None
    saved = json.loads((tmp_path / "data" / "settings.json").read_text(encoding="utf-8"))
    assert saved["model_name"].endswith("missing.pt")


@pytest.mark.model
def test_manager_reuses_and_reloads_detector(detector, tmp_path):
    manager = DetectionManager(AppPaths(home=tmp_path, models_dir=get_paths().models_dir))
    manager.save_settings(AppSettings(device="cpu"))
    first = manager.get_detector()
    assert manager.get_detector() is first  # cached
    manager.save_settings(AppSettings(device="cpu", confidence=0.5))
    assert manager.get_detector() is first  # thresholds don't need a reload
    manager.save_settings(AppSettings(device="auto"))
    assert manager.get_detector() is not first  # device change reloads


def test_unknown_or_legacy_theme_falls_back_to_default():
    from utils.config import DEFAULT_THEME
    assert AppSettings(theme="Midnight Indigo").validated().theme == DEFAULT_THEME
    assert AppSettings(theme="Studio Maroon").validated().theme == "Studio Maroon"
