"""Startup dependency check."""

from __future__ import annotations

import importlib.util

import main


def test_all_dependencies_installed():
    assert main.missing_dependencies() == []


def test_missing_dependency_is_reported(monkeypatch, capsys):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "ultralytics" else real_find_spec(name, *a))
    assert main.missing_dependencies() == ["ultralytics"]
    monkeypatch.setattr("PyQt6.QtWidgets.QMessageBox.critical", lambda *a, **k: None)
    main.report_missing(["ultralytics"])
    assert "pip install -r requirements.txt" in capsys.readouterr().err
