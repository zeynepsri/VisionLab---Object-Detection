# PyInstaller recipe for the VisionLab desktop app.  Build with:  packaging\build.ps1
# Produces dist\VisionLab\VisionLab.exe (a folder build: starts faster than --onefile).
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent

datas = [(str(ROOT / "assets" / "icons"), "assets/icons")]
datas += collect_data_files("ultralytics")          # model/config YAML files
if (ROOT / "models" / "yolo11n.pt").is_file():      # default model: works offline from the first start
    datas.append((str(ROOT / "models" / "yolo11n.pt"), "models"))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=collect_submodules("ultralytics.nn") + ["PyQt6.QtSvg", "PyQt6.QtMultimedia"],
    excludes=["tkinter", "pytest", "pytest_qt", "IPython", "tensorboard", "pandas.tests", "torch.utils.tensorboard"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VisionLab", console=False,
          icon=str(ROOT / "assets" / "icons" / "app.ico"), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="VisionLab", upx=False)
